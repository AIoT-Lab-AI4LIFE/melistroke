"""Episode ownership constraints, structured audit support and restricted export status."""

from alembic import op

revision = "003"
down_revision = "002"


def upgrade():
    bind = op.get_bind()
    # A reviewed episode materializes at the first confirmed field. Its registry ID
    # is the only permitted target. The patient is taken from the parent record.
    bind.exec_driver_sql("""
    create or replace function clinical.check_episode_owner() returns trigger
    language plpgsql as $$
    declare target text;
    begin
      target=to_jsonb(new)->>tg_argv[0];
      if target is not null and (target=new.record_id or not exists(
          select from clinical.records r join clinical.records t on r.pid=t.pid
           where r.id=new.record_id and t.id=target and t.kind='stroke_episodes' and not t.void)) then
        raise exception 'Invalid episode reference' using errcode='23503';
      end if;
      return new;
    end $$;
    create unique index encounter_record_parent on clinical.records(id,eid);
    alter table clinical.encounter_episodes add column eid text;
    update clinical.encounter_episodes x set eid=r.eid from clinical.records r where r.id=x.record_id;
    alter table clinical.encounter_episodes alter column eid set not null;
    alter table clinical.encounter_episodes add foreign key(record_id,eid) references clinical.records(id,eid);
    create unique index one_encounter_episode on clinical.encounter_episodes(eid,stroke_episode_id);
    create or replace function clinical.anchor_link() returns trigger language plpgsql as $$
    begin
      select eid into new.eid from clinical.records where id=new.record_id;
      return new;
    end $$;
    create trigger anchor_link before insert or update on clinical.encounter_episodes
      for each row execute function clinical.anchor_link();
    create index decisions_by_review on review.decisions(rid,field_key,aid);
    create index record_id_for_history on review.decision_evidence(decision_id);
    """)
    for name in [
        "stroke_episodes",
        "encounter_episodes",
        "neurological_assessments",
        "follow_ups",
    ]:
        key = (
            "previous_stroke_episode_id"
            if name == "stroke_episodes"
            else "stroke_episode_id"
        )
        bind.exec_driver_sql(f"""
          alter table clinical.{name} add foreign key({key}) references clinical.records(id);
          create trigger episode_owner before insert or update on clinical.{name}
          for each row execute function clinical.check_episode_owner('{key}');
        """)


def downgrade():
    raise RuntimeError("Restore a verified backup instead of deleting clinical data.")
