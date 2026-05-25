import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.sequence.benchmark_cv import (
    iter_grouped_cv_splits,
    save_metric_summary,
    save_test_metrics_and_confusion_matrix,
)
from src.sequence.benchmark_loader import load_sequence_benchmark
from src.sequence.classification_utils import (
    remap_stroke_labels,
    resolve_positive_labels,
    resolve_task_num_classes,
)
from src.sequence.dataset import SequenceDataset
from src.sequence.ethos_dataset import EthosSequenceDataset
from src.sequence.ethos_note_fusion import EthosCorelikeNoteFusionModel
from src.sequence.ethos_tokenizer import EthosSequenceTokenizer
from src.sequence.ethos_trainer import EthosSequenceTrainer
from src.sequence.graph_builder import build_adjacency_matrix_from_sequences
from src.sequence.losses import ODEGATCompositeLoss
from src.sequence.note_fusion import build_note_aware_model
from src.sequence.note_text_encoder import ChunkedNoteTextEncoder
from src.sequence.trainer import SequenceTrainer
from src.utils import set_seed, setup_logger


def compute_seq_stats(X_seq, lengths):
    parts = []
    for i, L in enumerate(lengths):
        if L > 0:
            parts.append(X_seq[i, :L])
    if not parts:
        stacked = np.zeros((1, X_seq.shape[2]), dtype=np.float32)
    else:
        stacked = np.concatenate(parts, axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def compute_static_stats(X_static):
    if X_static is None or X_static.size == 0:
        return None, None
    mean = X_static.mean(axis=0)
    std = X_static.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def normalize_seq(X_seq, mean, std):
    return (X_seq - mean[None, None, :]) / std[None, None, :]


def normalize_static(X_static, mean, std):
    if X_static is None:
        return None
    return (X_static - mean[None, :]) / std[None, :]


def resolve_time_index(model_cfg, feature_meta):
    if model_cfg.get('time_mode', 'feature') == 'uniform':
        return None
    if 'time_feature_index' in model_cfg:
        return int(model_cfg['time_feature_index'])
    time_name = model_cfg.get('time_feature_name', 'delta_days')
    if feature_meta and 'dyn_feature_names' in feature_meta:
        names = feature_meta['dyn_feature_names']
        if time_name in names:
            return int(names.index(time_name))
    return None


def build_times_from_raw(X_seq_raw, lengths, time_index, time_scale):
    if time_index is None:
        return None
    delta = X_seq_raw[:, :, time_index]
    delta = np.where(delta < 0, 0.0, delta)
    times = np.cumsum(delta, axis=1)
    if time_scale and time_scale > 0:
        times = times / float(time_scale)
    return times.astype(np.float32)


def align_meta_with_task_labels(meta_df, y_raw, y_task):
    meta = meta_df.copy()
    meta.sort_values('idx', inplace=True)
    meta.reset_index(drop=True, inplace=True)

    if len(meta) != len(y_task):
        raise ValueError(
            f"meta_csv length ({len(meta)}) does not match sequence labels length ({len(y_task)})."
        )

    idx_array = meta['idx'].to_numpy(dtype=np.int64)
    if idx_array.min() < 0 or idx_array.max() >= len(y_task):
        raise ValueError('meta_csv idx values are out of range for the loaded sequence labels.')

    meta['stroke_label_raw'] = np.asarray(y_raw, dtype=np.int64)[idx_array]
    meta['stroke_label'] = np.asarray(y_task, dtype=np.int64)[idx_array]
    return meta


def compute_balanced_class_weights(y_train, num_classes):
    counts = np.bincount(y_train, minlength=int(num_classes))
    total = counts.sum()
    weights = np.zeros_like(counts, dtype=np.float32)
    for i, c in enumerate(counts):
        weights[i] = (total / (len(counts) * c)) if c > 0 else 0.0
    return counts, weights


def reconstruct_history_hadm_ids(meta_df, visit_df, max_len):
    visit = visit_df[['subject_id', 'hadm_id', 'admittime']].copy()
    visit['admittime'] = pd.to_datetime(visit['admittime'])
    visit.sort_values(['subject_id', 'admittime', 'hadm_id'], inplace=True)

    subject_to_hadm = {}
    subject_to_pos = {}
    for subject_id, grp in visit.groupby('subject_id'):
        hadm_list = grp['hadm_id'].astype(np.int64).tolist()
        subject_to_hadm[int(subject_id)] = hadm_list
        subject_to_pos[int(subject_id)] = {int(h): idx for idx, h in enumerate(hadm_list)}

    out = np.full((len(meta_df), int(max_len)), -1, dtype=np.int64)
    for row_idx, row in meta_df.iterrows():
        subject_id = int(row['subject_id'])
        hadm_id = int(row['hadm_id'])
        hadm_list = subject_to_hadm.get(subject_id)
        pos_map = subject_to_pos.get(subject_id)
        if hadm_list is None or pos_map is None or hadm_id not in pos_map:
            continue
        pos = pos_map[hadm_id]
        hist = hadm_list[:pos][-int(max_len):]
        if hist:
            out[row_idx, : len(hist)] = np.asarray(hist, dtype=np.int64)
    return out


def collect_note_text_map(visit_df, text_col):
    note_df = visit_df[['hadm_id', text_col]].copy()
    note_df = note_df.drop_duplicates(subset=['hadm_id'], keep='last')
    note_df[text_col] = note_df[text_col].fillna('').astype(str)
    return {int(row.hadm_id): row[text_col] for _, row in note_df.iterrows()}


def build_note_embedding_cache_path(cache_dir, source_key, encoder):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.md5(str(source_key).encode('utf-8')).hexdigest()[:8]
    filename = f"note_emb_{encoder.cache_key()}_{source_hash}.npz"
    return cache_dir / filename


def build_note_tensor_from_aligned_visits(visit_ids, note_texts, encoder_cfg, logger, source_key):
    if visit_ids is None or note_texts is None:
        raise ValueError('visit_ids and note_texts are required to build aligned note tensors.')

    visit_ids = np.asarray(visit_ids)
    note_texts = np.asarray(note_texts, dtype=object)
    note_map = {}
    for visit_id, note_text in zip(visit_ids.reshape(-1), note_texts.reshape(-1)):
        visit_id = int(visit_id)
        if visit_id < 0:
            continue
        text_value = '' if note_text is None else str(note_text)
        if visit_id not in note_map or (not note_map[visit_id] and text_value):
            note_map[visit_id] = text_value

    logger.info(f"Prepared aligned visit-note map | unique_visits={len(note_map)}")
    encoder = ChunkedNoteTextEncoder(encoder_cfg, logger=logger)
    cache_path = build_note_embedding_cache_path(
        cache_dir=encoder_cfg.get('cache_dir', './cache/sequence_note_embeddings'),
        source_key=source_key,
        encoder=encoder,
    )
    visit_to_emb = encoder.encode_note_map(note_map, cache_path=cache_path)

    note_dim = encoder.hidden_dim
    X_note = np.zeros((visit_ids.shape[0], visit_ids.shape[1], note_dim), dtype=np.float32)
    for i in range(visit_ids.shape[0]):
        for t in range(visit_ids.shape[1]):
            visit_id = int(visit_ids[i, t])
            if visit_id >= 0 and visit_id in visit_to_emb:
                X_note[i, t, :] = visit_to_emb[visit_id]
    return X_note, note_dim


def build_note_tensor_for_sequences(meta_df, visit_df, encoder_cfg, logger, max_len):
    history_hadm_ids = reconstruct_history_hadm_ids(meta_df, visit_df, max_len=max_len)
    note_map_all = collect_note_text_map(visit_df, text_col=encoder_cfg.get('text_col', 'note_text'))
    aligned_texts = np.full(history_hadm_ids.shape, '', dtype=object)
    for i in range(history_hadm_ids.shape[0]):
        for t in range(history_hadm_ids.shape[1]):
            hadm_id = int(history_hadm_ids[i, t])
            if hadm_id >= 0:
                aligned_texts[i, t] = note_map_all.get(hadm_id, '')
    logger.info(
        f"Reconstructed history admissions for note alignment | unique_hadm={len({int(h) for h in history_hadm_ids.reshape(-1) if int(h) >= 0})}"
    )
    return build_note_tensor_from_aligned_visits(
        visit_ids=history_hadm_ids,
        note_texts=aligned_texts,
        encoder_cfg=encoder_cfg,
        logger=logger,
        source_key=encoder_cfg['visit_csv'],
    )


def build_ethos_note_model(model_cfg, vocab_size, note_dim, num_classes):
    tok_cfg = model_cfg.get('tokenizer', {})
    return EthosCorelikeNoteFusionModel(
        vocab_size=int(vocab_size),
        max_seq_len=int(tok_cfg.get('max_seq_len', 512)),
        num_classes=int(num_classes),
        note_input_dim=int(note_dim),
        transformer_cfg=model_cfg.get('transformer', {}),
        note_branch_cfg=model_cfg.get('note_sequence_encoder', {}),
        late_fusion_cfg=model_cfg.get('late_fusion', {}),
    )
def main(config_path='configs/sequence_note_fusion_config.yaml', experiment=None):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    exp_name = experiment or config.get('run_experiment')
    if not exp_name:
        raise ValueError('run_experiment is not set in config and --experiment not provided.')
    if exp_name not in config.get('experiments', {}):
        raise ValueError(f"Experiment '{exp_name}' not found in config.")

    exp_cfg = config['experiments'][exp_name]
    config['model'] = exp_cfg['model']
    config['training'] = exp_cfg['training']
    config['loss'] = exp_cfg.get('loss', {})
    task_num_classes = resolve_task_num_classes(
        config, fallback=int(config['model'].get('num_classes', 3))
    )
    config.setdefault('task', {})
    config['task']['num_classes'] = task_num_classes
    config['model']['num_classes'] = task_num_classes

    set_seed(config['cv']['random_state'])

    root_output = config['paths']['root_output_dir']
    output_dir = os.path.join(root_output, exp_name)
    log_dir = os.path.join(output_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    logger = setup_logger(log_dir, f'sequence_note_{exp_name}')

    data_cfg = config['paths']
    benchmark = load_sequence_benchmark(config)
    X_seq = benchmark.X_seq
    X_static = benchmark.X_static
    lengths = benchmark.lengths
    y_raw = benchmark.y_raw
    subject_ids = benchmark.groups

    meta_df = benchmark.meta_df
    positive_labels = resolve_positive_labels(config)
    y = remap_stroke_labels(y_raw, task_num_classes, positive_labels=positive_labels)
    meta_df = align_meta_with_task_labels(meta_df, y_raw=y_raw, y_task=y)

    feature_meta = benchmark.feature_meta
    model_cfg = config['model']
    model_type = str(model_cfg.get('type', model_cfg.get('base_type', 'lstm'))).lower()
    time_index = resolve_time_index(model_cfg, feature_meta)
    time_scale = float(model_cfg.get('time_scale', 365.0))

    note_cfg = dict(config.get('note_encoder', {}))
    if benchmark.note_texts is not None and benchmark.visit_ids is not None:
        X_note, note_dim = build_note_tensor_from_aligned_visits(
            visit_ids=benchmark.visit_ids,
            note_texts=benchmark.note_texts,
            encoder_cfg=note_cfg,
            logger=logger,
            source_key=benchmark.source_key,
        )
    else:
        full_visit_df = pd.read_csv(data_cfg['visit_csv'])
        if 'note_text' not in full_visit_df.columns:
            raise ValueError(f"visit_csv does not contain note_text: {data_cfg['visit_csv']}")
        note_cfg['visit_csv'] = data_cfg['visit_csv']
        X_note, note_dim = build_note_tensor_for_sequences(
            meta_df=meta_df,
            visit_df=full_visit_df,
            encoder_cfg=note_cfg,
            logger=logger,
            max_len=X_seq.shape[1],
        )
    logger.info(
        f"Loaded benchmark format={benchmark.data_format} | seq={X_seq.shape} | "
        f"static={None if X_static is None else X_static.shape}"
    )
    logger.info(f"Built note tensor: {X_note.shape} | note_dim={note_dim}")
    logger.info(f"Model type: {model_type} | task_num_classes={task_num_classes}")

    n_folds = int(config['cv']['n_folds'])
    all_fold_metrics = []

    for fold in iter_grouped_cv_splits(
        y=y,
        groups=subject_ids,
        n_folds=n_folds,
        val_ratio=float(config['cv'].get('val_ratio', 0.1)),
        random_state=int(config['cv']['random_state']),
    ):
        fold_id = fold.fold_id
        train_idx = fold.train_idx
        val_idx = fold.val_idx
        test_idx = fold.test_idx
        logger.info(f"\n=== FOLD {fold_id}/{n_folds} ===")

        X_seq_train_raw = X_seq[train_idx].copy()
        X_seq_val_raw = X_seq[val_idx].copy()
        X_seq_test_raw = X_seq[test_idx].copy()
        X_note_train = X_note[train_idx].copy()
        X_note_val = X_note[val_idx].copy()
        X_note_test = X_note[test_idx].copy()
        lengths_train = lengths[train_idx].copy()
        lengths_val = lengths[val_idx].copy()
        lengths_test = lengths[test_idx].copy()

        if X_static is not None:
            X_static_train = X_static[train_idx].copy()
            X_static_val = X_static[val_idx].copy()
            X_static_test = X_static[test_idx].copy()
        else:
            X_static_train = None
            X_static_val = None
            X_static_test = None

        y_train = y[train_idx]
        y_val = y[val_idx]
        y_test = y[test_idx]
        logger.info(
            f"Split sizes | train: {len(train_idx)} | val: {len(val_idx)} | test: {len(test_idx)}"
        )
        counts, weights = compute_balanced_class_weights(y_train, task_num_classes)
        config['training']['class_weights'] = weights.tolist()
        logger.info(
            f"Train label counts={counts.tolist()} | class_weights={weights.round(4).tolist()}"
        )

        times_train = build_times_from_raw(X_seq_train_raw, lengths_train, time_index, time_scale)
        times_val = build_times_from_raw(X_seq_val_raw, lengths_val, time_index, time_scale)
        times_test = build_times_from_raw(X_seq_test_raw, lengths_test, time_index, time_scale)

        if model_type == 'ethos_transformer':
            tok_cfg = model_cfg.get('tokenizer', {})
            tokenizer = EthosSequenceTokenizer(
                n_quantiles=int(tok_cfg.get('n_quantiles', 10)),
                max_seq_len=int(tok_cfg.get('max_seq_len', 512)),
                dynamic_top_k=int(tok_cfg.get('dynamic_top_k', 12)),
                static_top_k=int(tok_cfg.get('static_top_k', 8)),
                time_feature_index=time_index,
                include_time_tokens=bool(tok_cfg.get('include_time_tokens', True)),
                num_classes=task_num_classes,
            )
            tokenizer.fit(
                X_seq=X_seq_train_raw,
                lengths=lengths_train,
                X_static=X_static_train,
                times=times_train,
            )

            tokenized_train = tokenizer.transform(
                X_seq=X_seq_train_raw,
                lengths=lengths_train,
                y=y_train,
                X_static=X_static_train,
                times=times_train,
            )
            tokenized_val = tokenizer.transform(
                X_seq=X_seq_val_raw,
                lengths=lengths_val,
                y=y_val,
                X_static=X_static_val,
                times=times_val,
            )
            tokenized_test = tokenizer.transform(
                X_seq=X_seq_test_raw,
                lengths=lengths_test,
                y=y_test,
                X_static=X_static_test,
                times=times_test,
            )

            tok_dir = os.path.join(output_dir, 'tokenizers')
            os.makedirs(tok_dir, exist_ok=True)
            tok_meta_path = os.path.join(tok_dir, f'ethos_tokenizer_fold_{fold_id}.json')
            tokenizer.dump_metadata(tok_meta_path)
            logger.info(
                f"ETHOS tokenizer | vocab_size={tokenizer.vocab_size} | "
                f"dyn={len(tokenizer.dynamic_indices)} | sta={len(tokenizer.static_indices)}"
            )

            train_ds = EthosSequenceDataset(
                tokenized_train,
                meta_idx=train_idx,
                note_seq=X_note_train,
                visit_lengths=lengths_train,
            )
            val_ds = EthosSequenceDataset(
                tokenized_val,
                meta_idx=val_idx,
                note_seq=X_note_val,
                visit_lengths=lengths_val,
            )
            test_ds = EthosSequenceDataset(
                tokenized_test,
                meta_idx=test_idx,
                note_seq=X_note_test,
                visit_lengths=lengths_test,
            )

            model = build_ethos_note_model(
                model_cfg=model_cfg,
                vocab_size=tokenizer.vocab_size,
                note_dim=note_dim,
                num_classes=task_num_classes,
            )
            trainer = EthosSequenceTrainer(
                model,
                train_ds,
                val_ds,
                config,
                logger,
                fold_id,
                output_dir,
                label_token_ids=tokenizer.label_token_ids,
                model_name='ethos_note_fusion',
            )
        else:
            seq_mean, seq_std = compute_seq_stats(X_seq_train_raw, lengths_train)
            X_seq_train = normalize_seq(X_seq_train_raw, seq_mean, seq_std)
            X_seq_val = normalize_seq(X_seq_val_raw, seq_mean, seq_std)
            X_seq_test = normalize_seq(X_seq_test_raw, seq_mean, seq_std)

            static_mean, static_std = compute_static_stats(X_static_train)
            X_static_train = normalize_static(X_static_train, static_mean, static_std)
            X_static_val = normalize_static(X_static_val, static_mean, static_std)
            X_static_test = normalize_static(X_static_test, static_mean, static_std)

            criterion = None
            if model_type == 'ode_gat':
                loss_cfg = config.get('loss', {})
                criterion = ODEGATCompositeLoss(
                    lambda_1=float(loss_cfg.get('lambda_1', 0.1)),
                    lambda_2=float(loss_cfg.get('lambda_2', 0.01)),
                    ce_mode=str(loss_cfg.get('ce_mode', 'last')),
                    classification_loss=str(loss_cfg.get('classification_loss', 'cross_entropy')),
                    focal_gamma=float(loss_cfg.get('focal_gamma', 2.0)),
                    class_weights=weights.tolist(),
                )

            train_ds = SequenceDataset(
                X_seq_train,
                lengths_train,
                y_train,
                X_static=X_static_train,
                meta_idx=train_idx,
                times=times_train,
                X_note=X_note_train,
            )
            val_ds = SequenceDataset(
                X_seq_val,
                lengths_val,
                y_val,
                X_static=X_static_val,
                meta_idx=val_idx,
                times=times_val,
                X_note=X_note_val,
            )
            test_ds = SequenceDataset(
                X_seq_test,
                lengths_test,
                y_test,
                X_static=X_static_test,
                meta_idx=test_idx,
                times=times_test,
                X_note=X_note_test,
            )

            static_dim = X_static.shape[1] if X_static is not None else 0
            model = build_note_aware_model(
                model_cfg,
                input_dim=X_seq.shape[2],
                static_dim=static_dim,
                note_dim=note_dim,
            )

            if model_type == 'ode_gat':
                base_model = model.base_model
                adj = build_adjacency_matrix_from_sequences(
                    X_seq_train,
                    lengths_train,
                    threshold=float(model_cfg.get('adj_threshold', 0.3)),
                )
                base_model.set_adj_matrix(adj)

            trainer = SequenceTrainer(
                model,
                train_ds,
                val_ds,
                config,
                logger,
                fold_id,
                output_dir,
                model_name=f'{model_type}_note_fusion',
                criterion=criterion,
            )

        trainer.train()

        test_loader = trainer._get_loader(test_ds, shuffle=False)
        test_eval = trainer.evaluate(test_loader)
        if isinstance(test_eval, tuple) and len(test_eval) == 4:
            test_metrics, _, _, _ = test_eval
        else:
            test_metrics, _ = test_eval

        trainer.save_predictions(test_loader, meta_df)
        save_test_metrics_and_confusion_matrix(
            test_metrics=test_metrics,
            fold_id=fold_id,
            fold_res_dir=os.path.join(output_dir, 'results'),
            task_num_classes=task_num_classes,
        )
        all_fold_metrics.append(test_metrics)

    if save_metric_summary(all_fold_metrics, output_dir):
        logger.info('Final summary saved.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run note-fusion sequence experiments.')
    parser.add_argument('--config', type=str, default='configs/sequence_note_fusion_config.yaml')
    parser.add_argument('--experiment', type=str, default=None)
    args = parser.parse_args()
    main(args.config, experiment=args.experiment)
