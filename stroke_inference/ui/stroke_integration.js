(function () {
  'use strict';
  const API_BASE = (window.STROKE_API_BASE || window.location.origin).replace(/\/$/, '');
  const $ = (id) => document.getElementById(id);
  const state = { schema: null, assessment: null, horizon: 0, trend: 0, visitCounter: 0, sharedEnabled: false, recordPreview: null };
  const contextFields = [
    ['atrial_fibrillation', 'Rung nhĩ'], ['heart_failure', 'Suy tim'],
    ['hypertension', 'Tăng huyết áp'], ['diabetes', 'Đái tháo đường'],
    ['prior_stroke', 'Tiền sử đột quỵ'], ['prior_tia', 'Tiền sử TIA'],
    ['vascular_disease', 'Bệnh mạch máu'], ['cardiovascular_disease', 'Bệnh tim mạch'],
    ['hypertension_treatment', 'Điều trị tăng huyết áp'], ['lvh', 'Phì đại thất trái']
  ];
  const groupLabels = {
    structured: 'Dữ liệu có cấu trúc', notes: 'Ghi chú lâm sàng', icd: 'Chẩn đoán ICD',
    labs: 'Xét nghiệm', demographics: 'Nhân khẩu học', visit_timing: 'Khoảng cách giữa visit'
  };
  const assumptionLabels = {
    restricted_to_af_subgroup: 'Chỉ dùng cho người có rung nhĩ được ghi nhận.',
    official_population_age_55_to_84: 'Framingham gốc áp dụng cho tuổi 55–84.',
    official_population_stroke_free_at_baseline: 'Framingham gốc dành cho người chưa từng đột quỵ.',
    official_population_eligibility_unknown: 'Thiếu thông tin để xác định quần thể áp dụng.',
    antihypertensive_treatment_undocumented_assumed_untreated: 'Chưa ghi điều trị huyết áp; công thức giả định chưa điều trị.',
    smoking_undocumented_assumed_noncurrent: 'Chưa ghi hút thuốc; công thức giả định không hút hiện tại.',
    lvh_unobserved_assumed_absent: 'Chưa ghi phì đại thất trái; công thức giả định không có.',
    ecg_lvh_unobserved_assumed_absent: 'Chưa có xác nhận ECG về phì đại thất trái.',
    adapted_observed_items_only: 'Chỉ dùng các thành phần có trong dữ liệu.',
    unobserved_lifestyle_and_social_domains_excluded: 'Chưa bao gồm các yếu tố lối sống và xã hội.',
    not_the_official_total_brain_care_score: 'Không phải Brain Care Score đầy đủ.',
    not_a_stroke_probability: 'Không phải xác suất đột quỵ.',
    af_not_documented: 'Chưa xác nhận có hay không rung nhĩ.',
    'derived_from_icd_and_history; absence_of_code_is_not_confirmed_absence': 'Suy ra từ lịch sử/ICD; không có mã chưa chứng minh không mắc bệnh.'
  };
  const missingLabels = {
    blood_pressure_or_hba1c_or_cholesterol_or_bmi_or_smoking: 'Huyết áp, HbA1c, cholesterol toàn phần, BMI hoặc hút thuốc'
  };
  const recordWarningLabels = {
    'clinical-time-unknown': 'Hồ sơ chưa có thời gian lâm sàng rõ ràng',
    'encounter-ineligible': 'Lần khám chưa kết thúc trước mốc dự đoán',
    'older-visits-excluded': 'Một số lần khám cũ vượt giới hạn model đã được bỏ qua',
    'observation-time-ineligible': 'Chỉ số không có thời gian hợp lệ trong lần khám',
    'lab-unit-or-value-unsupported': 'Giá trị hoặc đơn vị xét nghiệm chưa có mapping an toàn'
  };

  function esc(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (c) =>
      ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  }
  function fmt(value, digits) { return Number(value).toLocaleString('vi-VN', { maximumFractionDigits: digits == null ? 1 : digits }); }
  function scoreText(value) { return Number(value).toFixed(4).replace('.', ','); }
  function dateText(value) {
    if (!value) return '—';
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString('vi-VN', { year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false, timeZoneName: 'short' });
  }
  const icons = {
    person: '<circle cx="12" cy="7" r="4"/><path d="M4.5 21a7.5 7.5 0 0 1 15 0"/>',
    diagnosis: '<rect x="4" y="4" width="16" height="18" rx="2"/><path d="M9 2h6v4H9zM8 11h8m-8 5h5"/>',
    labs: '<path d="M9 3h6m-5 0v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3M8 15h8"/>',
    notes: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8l-6-6Zm0 0v6h6M8 13h8m-8 4h5"/>',
    heart: '<path d="M12 21s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 11c0 5.6-7 10-7 10Z"/>'
  };
  function groupIcon(name) {
    return '<span class="groupIcon"><svg viewBox="0 0 24 24" aria-hidden="true">' + icons[name] + '</svg></span>';
  }
  function groupTitle(name, label) {
    return '<div class="groupTitle">' + groupIcon(name) + '<b>' + esc(label) + '</b></div>';
  }
  function field(label, cls, type, placeholder) {
    return '<label class="field si-field"><span>' + esc(label) + '</span><input class="' + cls + '" type="' + (type || 'text') + '"' +
      (type === 'number' ? ' step="any"' : '') + ' placeholder="' + esc(placeholder || '') + '"></label>';
  }
  function optionSelect(label, cls, options) {
    return '<label class="field si-field"><span>' + esc(label) + '</span><select class="' + cls + '">' +
      options.map((row) => '<option value="' + esc(row[0]) + '">' + esc(row[1]) + '</option>').join('') + '</select></label>';
  }
  function status(id, message, error) {
    $(id).textContent = message;
    $(id).classList.toggle('error', !!error);
  }
  function timeline(step) {
    document.querySelectorAll('.timelineStep').forEach((node, index) => {
      node.classList.toggle('active', index === step - 1);
      node.classList.toggle('done', index < step - 1);
      if (index === step - 1) node.setAttribute('aria-current', 'step');
      else node.removeAttribute('aria-current');
    });
    $('timelineProgress').style.width = step === 1 ? '0%' : step === 2 ? '50%' : '100%';
  }
  async function api(path, options) {
    options = options || {};
    const headers = new Headers(options.headers || {});
    const token = typeof window.getMeliAccessToken === 'function' ? await window.getMeliAccessToken() : window.MELI_ACCESS_TOKEN;
    if (token) headers.set('Authorization', token.startsWith('Bearer ') ? token : 'Bearer ' + token);
    if (window.MELI_TENANT_ID) headers.set('x-tenant-id', window.MELI_TENANT_ID);
    const response = await fetch(API_BASE + path, { ...options, headers: headers });
    let data;
    try { data = await response.json(); } catch (_) { data = {}; }
    if (!response.ok) {
      const detail = data.detail;
      const message = Array.isArray(detail)
        ? detail.slice(0, 3).map((item) => (item.loc || []).join('.') + ': ' + item.msg).join('; ')
        : (typeof detail === 'string' ? detail : 'HTTP ' + response.status);
      throw new Error(message);
    }
    return data;
  }
  function labOptions() {
    const labs = state.schema ? state.schema.labs : [];
    return '<option value="">Chọn xét nghiệm</option>' + labs.map((lab) =>
      '<option value="' + esc(lab.name) + '">' + esc(lab.label_vi) + '</option>').join('');
  }
  function addLab(visitNode, data) {
    const row = document.createElement('div');
    row.className = 'si-lab-row';
    row.innerHTML = '<label class="field si-field"><span>Xét nghiệm</span><select class="si-lab-name">' + labOptions() + '</select></label>' +
      field('Giá trị', 'si-lab-value', 'number', '0') +
      field('Đơn vị chuẩn của model', 'si-lab-unit', 'text', 'Chọn xét nghiệm') +
      field('Cận dưới', 'si-lab-low', 'number', 'Tùy chọn') +
      field('Cận trên', 'si-lab-high', 'number', 'Tùy chọn') +
      field('Nguồn ngưỡng', 'si-lab-source', 'text', 'Phiếu xét nghiệm') +
      '<button class="si-icon-button si-remove-lab" type="button" aria-label="Xóa xét nghiệm">×</button>';
    visitNode.querySelector('.si-labs').appendChild(row);
    row.querySelector('.si-lab-unit').readOnly = true;
    if (data) {
      row.querySelector('.si-lab-name').value = data.name || '';
      row.querySelector('.si-lab-value').value = data.value == null ? '' : data.value;
      row.querySelector('.si-lab-unit').value = data.unit || '';
      row.querySelector('.si-lab-low').value = data.reference_low == null ? '' : data.reference_low;
      row.querySelector('.si-lab-high').value = data.reference_high == null ? '' : data.reference_high;
      row.querySelector('.si-lab-source').value = data.reference_source || '';
    }
  }
  function addVisit(data) {
    const index = ++state.visitCounter;
    const node = document.createElement('article');
    node.className = 'si-visit';
    node.innerHTML = '<div class="si-visit-head"><div><strong>Lần khám ' + index + '</strong><span class="si-visit-caption"></span></div><div class="si-visit-actions">' +
      '<button class="si-toggle-visit" type="button" aria-expanded="true" aria-controls="siVisitBody' + index + '"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 15 6-6 6 6"/></svg><span>Thu gọn</span></button>' +
      '<button class="si-remove-visit" type="button">Xóa lần khám</button></div></div>' +
      '<div class="si-visit-body" id="siVisitBody' + index + '"><div class="inputGroups si-visit-groups">' +
      '<div class="inputGroup">' + groupTitle('person', 'Thông tin lần khám') + '<div class="fieldGrid si-form-grid">' +
      field('Mã lần khám', 'si-visit-id', 'text', 'visit-001') +
      field('Nhập viện *', 'si-admit', 'datetime-local') +
      field('Ra viện *', 'si-discharge', 'datetime-local') +
      field('Tuổi *', 'si-age', 'number') +
      optionSelect('Giới tính *', 'si-sex', [['', 'Chọn giới tính'], ['M', 'Nam'], ['F', 'Nữ'], ['UNKNOWN', 'Chưa rõ']]) +
      optionSelect('Nhóm dân số theo dữ liệu nội bộ', 'si-race', [['OTHER', 'OTHER']]) + '</div></div>' +
      '<div class="inputGroup">' + groupTitle('diagnosis', 'Chẩn đoán ICD') +
      '<label class="field si-field"><span>Mã ICD</span><textarea class="si-icd" placeholder="10:I10, 10:E119"></textarea></label>' +
      '<p class="si-help">Các mã cách nhau bằng dấu phẩy hoặc xuống dòng, có tiền tố 9: hoặc 10:.</p></div>' +
      '<details class="inputGroup si-full-group" open><summary>' + groupIcon('labs') + '<b>Xét nghiệm</b></summary><div>' +
      '<div class="si-inline-head"><p class="si-help">Nhập giá trị theo đơn vị chuẩn được hiển thị. Khoảng tham chiếu và nguồn là tùy chọn.</p><button class="si-btn si-btn-light si-add-lab" type="button">+ Thêm xét nghiệm</button></div>' +
      '<div class="si-labs"></div></div></details>' +
      '<details class="inputGroup si-full-group"><summary>' + groupIcon('notes') + '<b>Ghi chú tiếng Việt</b></summary><div class="fieldGrid si-form-grid">' +
      '<label class="field si-field"><span>Ghi chú ra viện tiếng Việt</span><textarea class="si-note-discharge" placeholder="Nội dung tiếng Việt gốc trong hồ sơ"></textarea></label>' +
      '<label class="field si-field"><span>Báo cáo chẩn đoán hình ảnh tiếng Việt</span><textarea class="si-note-radiology" placeholder="Nội dung tiếng Việt gốc trong hồ sơ"></textarea></label></div></details>' +
      '<details class="inputGroup si-full-group"><summary>' + groupIcon('heart') + '<b>Thang điểm đối chiếu</b></summary><div>' +
      '<p class="si-help">Các trường tùy chọn phục vụ tính thang điểm. Để trống khi chưa rõ, không suy đoán thành “Không”.</p>' +
      '<div class="fieldGrid si-form-grid">' + field('Huyết áp tâm thu (mmHg)', 'si-sbp', 'number') +
      field('Huyết áp tâm trương (mmHg)', 'si-dbp', 'number') + field('BMI', 'si-bmi', 'number') +
      optionSelect('Hút thuốc', 'si-smoking', [['', 'Chưa rõ'], ['current', 'Đang hút'], ['former_or_never', 'Không hút hiện tại']]) + '</div>' +
      '<div class="fieldGrid si-form-grid" style="margin-top:16px">' + contextFields.map((pair) =>
        optionSelect(pair[1], 'si-context-' + pair[0], [['', 'Chưa rõ'], ['true', 'Có'], ['false', 'Không']])).join('') +
      '</div></div></details></div></div>';
    $('siVisits').appendChild(node);
    if (data) {
      const set = (cls, value) => { node.querySelector(cls).value = value == null ? '' : value; };
      set('.si-visit-id', data.visit_id);
      set('.si-admit', data.admit_time ? localTime(data.admit_time) : '');
      set('.si-discharge', data.discharge_time ? localTime(data.discharge_time) : '');
      set('.si-age', data.demographics && data.demographics.age);
      set('.si-sex', data.demographics && data.demographics.sex || '');
      set('.si-race', data.demographics && data.demographics.race || 'OTHER');
      set('.si-icd', (data.diagnoses_icd || []).map((dx) => typeof dx === 'string' ? dx : dx.code).join(', '));
      set('.si-note-discharge', data.notes_vi && data.notes_vi.discharge);
      set('.si-note-radiology', data.notes_vi && data.notes_vi.radiology);
      const context = data.clinical_context || {};
      set('.si-sbp', context.systolic_bp); set('.si-dbp', context.diastolic_bp);
      set('.si-bmi', context.bmi); set('.si-smoking', context.smoking_status);
      contextFields.forEach((pair) => set('.si-context-' + pair[0], context[pair[0]] == null ? '' : String(context[pair[0]])));
      (data.labs || []).forEach((lab) => addLab(node, lab));
    }
    updateVisitCaption(node);
    return node;
  }
  function updateVisitCaption(node) {
    const admit = node.querySelector('.si-admit').value, discharge = node.querySelector('.si-discharge').value;
    const id = node.querySelector('.si-visit-id').value.trim();
    node.querySelector('.si-visit-caption').textContent = [id, admit && dateText(admit), discharge && 'đến ' + dateText(discharge)].filter(Boolean).join(' · ') || 'Chưa nhập thông tin lần khám';
  }
  function toggleVisit(node, expanded) {
    const button = node.querySelector('.si-toggle-visit');
    node.querySelector('.si-visit-body').hidden = !expanded;
    node.classList.toggle('is-collapsed', !expanded);
    button.setAttribute('aria-expanded', String(expanded));
    button.querySelector('span').textContent = expanded ? 'Thu gọn' : 'Mở rộng';
  }
  function optionalNumber(node, cls) {
    const value = node.querySelector(cls).value.trim();
    return value === '' ? null : Number(value);
  }
  function collectVisit(node, index) {
    const get = (cls) => node.querySelector(cls).value.trim();
    const admit = get('.si-admit'), discharge = get('.si-discharge'), age = get('.si-age');
    if (!admit || !discharge || !age || !get('.si-sex')) throw new Error('Visit ' + index + ': cần thời gian nhập/ra viện, tuổi và giới tính.');
    const diagnoses = get('.si-icd').split(/[,\n;]/).map((item) => item.trim()).filter(Boolean);
    const labs = [];
    const seen = new Set();
    node.querySelectorAll('.si-lab-row').forEach((row) => {
      const name = row.querySelector('.si-lab-name').value;
      const valueText = row.querySelector('.si-lab-value').value.trim();
      if (!name || valueText === '') throw new Error('Visit ' + index + ': mỗi lab cần tên và giá trị.');
      if (seen.has(name)) throw new Error('Visit ' + index + ': lab ' + name + ' bị lặp.');
      seen.add(name);
      const lab = { name: name, value: Number(valueText) };
      const unit = row.querySelector('.si-lab-unit').value.trim();
      if (!unit) throw new Error('Visit ' + index + ': chọn xét nghiệm để lấy đơn vị chuẩn của model.');
      lab.unit = unit;
      const low = optionalNumber(row, '.si-lab-low'), high = optionalNumber(row, '.si-lab-high');
      if (low != null) lab.reference_low = low;
      if (high != null) lab.reference_high = high;
      const source = row.querySelector('.si-lab-source').value.trim();
      if (source) lab.reference_source = source;
      labs.push(lab);
    });
    const context = {};
    [['systolic_bp', '.si-sbp'], ['diastolic_bp', '.si-dbp'], ['bmi', '.si-bmi']].forEach((pair) => {
      const value = optionalNumber(node, pair[1]); if (value != null) context[pair[0]] = value;
    });
    const smoking = get('.si-smoking'); if (smoking) context.smoking_status = smoking;
    contextFields.forEach((pair) => {
      const value = get('.si-context-' + pair[0]); if (value) context[pair[0]] = value === 'true';
    });
    const notes = {};
    if (get('.si-note-discharge')) notes.discharge = get('.si-note-discharge');
    if (get('.si-note-radiology')) notes.radiology = get('.si-note-radiology');
    return {
      visit_id: get('.si-visit-id') || 'visit-' + index,
      admit_time: new Date(admit).toISOString(), discharge_time: new Date(discharge).toISOString(),
      demographics: { age: Number(age), sex: get('.si-sex'), race: get('.si-race') || 'OTHER' },
      diagnoses_icd: diagnoses, labs: labs, notes_vi: notes,
      clinical_context: Object.keys(context).length ? context : null
    };
  }
  function collectRequest() {
    const patientId = $('siPatientId').value.trim();
    if (!patientId) { $('siPatientId').focus(); throw new Error('Cần mã bệnh nhân.'); }
    const indexTime = readIndexTime();
    const visits = Array.from($('siVisits').querySelectorAll('.si-visit'));
    if (!visits.length) throw new Error('Cần ít nhất một visit.');
    return { patient_id: patientId, index_time: indexTime, input_visits: visits.map((node, i) => {
      try { return collectVisit(node, i + 1); }
      catch (error) { toggleVisit(node, true); node.scrollIntoView({ block: 'start', behavior: 'smooth' }); throw error; }
    }) };
  }
  function localTime(value) {
    const date = new Date(value);
    if (!Number.isFinite(date.getTime())) return String(value).slice(0, 16);
    return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  }
  function recordParams() {
    const id = $('siRecordPatient').value;
    if (!id) { $('siRecordPatient').focus(); throw new Error('Cần chọn bệnh nhân trong danh sách hồ sơ.'); }
    return { patient_ref: 'Patient/' + id, index_time: readIndexTime(), time_policy: $('siRecordTimePolicy').value };
  }
  function readIndexTime() {
    const input = $('siIndexTime'), date = new Date(input.value);
    if (!input.checkValidity() || !Number.isFinite(date.getTime())) {
      input.setAttribute('aria-invalid', 'true');
      input.scrollIntoView({ block: 'center', behavior: 'smooth' });
      input.focus({ preventScroll: true });
      input.reportValidity();
      throw new Error('Cần nhập thời điểm nhập viện cần dự đoán tại trường được đánh dấu đỏ.');
    }
    input.removeAttribute('aria-invalid');
    return date.toISOString();
  }
  async function findRecords() {
    try {
      $('siRecordFind').disabled = true;
      const query = $('siRecordSearch').value.trim();
      const result = await api('/v1/melidata/patients?' + new URLSearchParams({ [$('siRecordSearchMode').value]: query }));
      $('siRecordPatient').innerHTML = '<option value="">Nhập hồ sơ mới bằng tay</option>' + (result.entry || []).map(e => {
        const p = e.resource, name = (p.name || []).map(n => n.text || (n.given || []).join(' ') + ' ' + (n.family || '')).join(', ');
        const identifier = ((p.identifier || [])[0] || {}).value || p.id;
        return '<option value="' + esc(p.id) + '" data-identifier="' + esc(identifier) + '">' + esc(name + ' · ' + identifier) + '</option>';
      }).join('');
      syncPatientSelection();
      state.recordPreview = null;
      status('siRecordStatus', 'Tìm thấy ' + (result.total || 0) + ' hồ sơ.', false);
    } catch (error) { status('siRecordStatus', error.message, true); }
    finally { $('siRecordFind').disabled = false; }
  }
  function syncPatientSelection() {
    const select = $('siRecordPatient'), selected = !!select.value;
    $('siPatientIdField').hidden = selected;
    $('siPatientIdField').closest('.si-record-meta').hidden = selected && state.sharedEnabled;
    if (selected) $('siPatientId').value = select.selectedOptions[0].dataset.identifier || select.value;
    state.recordPreview = null;
  }
  async function loadRecord() {
    try {
      $('siRecordLoad').disabled = true;
      const params = recordParams();
      const data = await api('/v1/stroke/context', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(params) });
      $('siVisits').innerHTML = ''; state.visitCounter = 0;
      $('siPatientId').value = data.input.patient_id;
      data.input.input_visits.forEach(addVisit);
      state.recordPreview = { params: JSON.stringify(params), digest: data.context_digest };
      status('siRecordStatus', 'Đã lấy ' + data.input.input_visits.length + ' lần khám. ' + (data.warnings.length ? data.warnings.length + ' lưu ý về dữ liệu; xem chi tiết ở kết quả.' : ''), false);
    } catch (error) { status('siRecordStatus', error.message, true); }
    finally { $('siRecordLoad').disabled = false; }
  }
  async function predictRecord() {
    try {
      $('siRecordPredict').disabled = true; timeline(2);
      const params = recordParams();
      if (state.recordPreview && state.recordPreview.params === JSON.stringify(params)) params.expected_context_digest = state.recordPreview.digest;
      status('siRecordStatus', 'Đang lấy hồ sơ và dự đoán…', false);
      const result = await api('/v1/stroke/predict-from-record', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(params) });
      renderAssessment(result);
      status('siRecordStatus', 'Đã dự đoán. Duyệt hoặc hiệu chỉnh kết quả trước khi lưu vào hồ sơ.', false);
    } catch (error) { timeline(1); status('siRecordStatus', error.message, true); }
    finally { $('siRecordPredict').disabled = false; }
  }
  async function publishAssessment() {
    if (!state.assessment) return;
    try {
      const review = collectReview();
      $('siPublish').disabled = true;
      setReviewDisabled(true);
      status('siPublishStatus', 'Đang lưu kết quả vào hồ sơ…', false);
      const patientRef = state.assessment.patient_ref || ($('siRecordPatient').value ? 'Patient/' + $('siRecordPatient').value : null);
      const result = await api('/v1/assessments/' + encodeURIComponent(state.assessment.assessment_id) + '/publish', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ accepted: true, patient_ref: patientRef, review: review }) });
      renderAssessment(result);
    } catch (error) {
      try {
        const fresh = await api('/v1/assessments/' + encodeURIComponent(state.assessment.assessment_id));
        state.assessment = fresh;
        if (fresh.review || fresh.publication && fresh.publication.publication_id) renderReview();
        else setReviewDisabled(false);
      } catch (_) { setReviewDisabled(false); }
      const published = state.assessment.publication && state.assessment.publication.status === 'published';
      $('siPublish').disabled = !!published;
      status('siPublishStatus', published ? 'Kết quả đã được lưu vào hồ sơ.' : error.message + ' Có thể thử lại để kiểm tra hoặc hoàn tất lần lưu này.', !published);
    }
  }
  function setReviewDisabled(disabled) {
    $('siReviewPanel').querySelectorAll('input, textarea, #siResetReview').forEach(node => { node.disabled = disabled; });
  }
  function renderReview() {
    const data = state.assessment, review = data.review;
    const locked = !!(data.publication && data.publication.publication_id);
    $('siReviewHorizons').innerHTML = data.prediction.horizons.map(h => {
      const approved = review ? review.horizons.find(item => item.label === h.label) : null;
      return '<tr><td>Trong ' + esc(h.horizon_days) + ' ngày<small>Đến ' + esc(dateText(h.end_time)) + '</small></td>' +
        '<td>' + esc(scoreText(h.probability)) + '</td><td><input class="si-reviewed-score" data-label="' + esc(h.label) + '" type="number" min="0" max="1" step="any" required aria-label="Điểm sau duyệt trong ' + esc(h.horizon_days) + ' ngày" value="' + esc(approved ? approved.score : h.probability) + '"></td></tr>';
    }).join('');
    $('siReviewNote').value = review ? review.note : '';
    setReviewDisabled(locked);
    $('siReviewMeta').textContent = review ? (review.modified ? 'Đã hiệu chỉnh' : 'Đã duyệt') + ' bởi ' + review.reviewed_by + ' · ' + dateText(review.reviewed_at) + (data.publication.status === 'published' ? '.' : '. Nội dung đã chốt; thử lưu lại để hoàn tất.') :
      locked ? 'Lần lưu đã được chốt với kết quả AI gốc.' : 'Các biểu đồ và phần giải thích bên dưới luôn mô tả kết quả AI gốc. Điểm sau duyệt được lưu riêng cùng nhận định.';
  }
  function collectReview() {
    // A legacy publication has no separate review; preserve its existing intent on retry.
    if (state.assessment.publication && state.assessment.publication.publication_id && !state.assessment.review) return null;
    const horizons = Array.from($('siReviewHorizons').querySelectorAll('input')).map(input => {
      if (!input.checkValidity() || !Number.isFinite(Number(input.value))) {
        input.focus(); input.reportValidity(); throw new Error('Điểm sau duyệt phải nằm trong khoảng 0 đến 1.');
      }
      return { label: input.dataset.label, score: Number(input.value) };
    });
    const note = $('siReviewNote').value.trim();
    const modified = horizons.some((h, i) => h.score !== state.assessment.prediction.horizons[i].probability);
    if (modified && !note) { $('siReviewNote').focus(); throw new Error('Cần ghi nhận xét hoặc lý do khi hiệu chỉnh điểm AI.'); }
    return { horizons: horizons, note: note };
  }
  function resultSummary(data) {
    const s = data.data_summary;
    const checkpoint = data.model && data.model.checkpoint_name || 'không rõ';
    const legacy = checkpoint !== 'haced_fold_1_best.pth';
    const cards = [
      [String(s.visits_used_by_model) + '/' + String(s.visits_received), 'Lần khám được dùng / đã nhập'],
      [String(s.lab_observations), 'Kết quả xét nghiệm'],
      [String(s.visits_with_notes), 'Lần khám có ghi chú'],
      [fmt(s.days_since_latest_visit, 1) + ' ngày', 'Từ lần khám gần nhất đến mốc dự đoán']
    ];
    $('siSummary').innerHTML = cards.map((item) => '<div class="si-summary-stat"><strong>' + esc(item[0]) + '</strong><span>' + esc(item[1]) + '</span></div>').join('');
    $('siDataSummary').innerHTML = [
      ['Lần khám đầu tiên', dateText(s.first_visit_time)], ['Lần khám gần nhất', dateText(s.latest_visit_time)],
      ['Thời điểm dự đoán', dateText(data.index_time)], ['Nguồn dữ liệu', data.source === 'melidata' ? 'Hồ sơ dùng chung' : data.source === 'upload' ? 'File ' + (data.source_filename || '') : 'Nhập trực tiếp']
    ].map((item) => '<div class="si-data-item"><span>' + esc(item[0]) + '</span><strong>' + esc(item[1]) + '</strong></div>').join('') +
      '<div class="si-data-note">' + esc(s.time_note) + '</div>' +
      (s.warnings || []).map((warning) => '<div class="si-data-note">' + esc(warning) + '</div>').join('') +
      ((data.context_summary || {}).warnings || []).map(w => '<div class="si-data-note">' + esc(recordWarningLabels[w.code] || w.code) + (w.lab ? ' · ' + esc((state.schema.labs.find(l => l.name === w.lab) || {}).label_vi || w.lab) : '') + '</div>').join('') +
      (legacy ? '<div class="si-data-note">Assessment này dùng checkpoint khác bản PhoBERT fold 1 hiện tại; không diễn giải theo mô tả của bản mới.</div>' : '');
  }
  function renderHorizons() {
    const prediction = state.assessment.prediction;
    $('siHorizons').innerHTML = prediction.horizons.map((h, index) =>
      '<button class="si-horizon' + (index === state.horizon ? ' active' : '') + '" type="button" aria-pressed="' + (index === state.horizon) + '" data-horizon="' + index + '">' +
      '<span>Trong ' + h.horizon_days + ' ngày</span><strong>' + scoreText(h.probability) + '</strong>' +
      '<small>Đến ' + esc(dateText(h.end_time)) + '</small></button>').join('');
    $('siPredictionFoot').textContent = 'Điểm HACED–PhoBERT chưa hiệu chuẩn xác suất. Ngưỡng mặc định: ' + scoreText(prediction.threshold) + '.';
    renderExplanation();
  }
  function renderComparators() {
    $('siComparators').innerHTML = state.assessment.comparators.map((item) => {
      let value = 'Chưa tính được', detail = '';
      if (item.status === 'scored') {
        if (item.unit === 'probability_10y') { value = fmt(item.value * 100, 1) + '%'; detail = 'Nguy cơ 10 năm trong quần thể áp dụng'; }
        if (item.unit === 'points') { value = fmt(item.value, 0) + ' điểm'; detail = 'Điểm thang đo cho người rung nhĩ'; }
        if (item.unit === 'observed_ratio') {
          const c = item.components || {};
          value = fmt(c.observed_points || 0, 1) + '/' + fmt(c.observed_max_points || 0, 1);
          detail = 'Điểm thành phần đã quan sát / điểm tối đa đã quan sát';
        }
      }
      const badge = item.status === 'scored' ? ['Đã tính', ''] : item.status === 'not_applicable' ? ['Không áp dụng', 'na'] : ['Thiếu dữ liệu', 'missing'];
      const missing = (item.missing_fields || []).map((name) => missingLabels[name] ||
        (state.schema && state.schema.field_labels_vi[name]) || name).join(', ');
      const notes = (item.assumptions || []).map((text) => assumptionLabels[text] || text).join(' ');
      return '<div class="si-comparator"><b>' + esc(item.label_vi) + '</b><strong>' + esc(value) + '</strong>' +
        '<p>' + esc(detail || (missing ? 'Thiếu: ' + missing : 'Không thuộc quần thể tính điểm hoặc chưa xác định.')) + '</p>' +
        '<span class="si-badge ' + badge[1] + '">' + badge[0] + '</span>' +
        (notes ? '<div class="si-note">' + esc(notes) + '</div>' : '') + '</div>';
    }).join('');
  }
  function renderTrend() {
    const trends = state.assessment.trends || [];
    const select = $('siTrendSelect');
    select.innerHTML = trends.map((trend, index) => '<option value="' + index + '">' + esc(trend.label_vi) +
      (trend.unit ? ' (' + esc(trend.unit) + ')' : '') + '</option>').join('');
    if (!trends.length) {
      $('siTrendChart').innerHTML = '<text x="360" y="140" text-anchor="middle" fill="#8092a1" font-size="14">Chưa có kết quả lab để vẽ xu hướng</text>';
      $('siTrendCaption').textContent = 'Nhập kết quả lab theo visit để hiển thị biểu đồ thật.';
      select.disabled = true;
      return;
    }
    select.disabled = false;
    select.value = String(state.trend);
    const trend = trends[state.trend] || trends[0];
    const allPoints = trend.points || [];
    const points = allPoints.slice(-12);
    const W = 720, H = 280, left = 62, right = 28, top = 28, bottom = 45;
    const values = points.map((p) => Number(p.value));
    points.forEach((p) => { if (p.reference_range) {
      if (p.reference_range.low != null) values.push(Number(p.reference_range.low));
      if (p.reference_range.high != null) values.push(Number(p.reference_range.high));
    }});
    let min = Math.min.apply(null, values), max = Math.max.apply(null, values);
    const margin = Math.max((max - min) * .18, Math.abs(max) * .06, 1);
    min -= margin; max += margin;
    const y = (v) => top + (max - v) / (max - min) * (H - top - bottom);
    const x = (i) => points.length === 1 ? (left + W - right) / 2 : left + i * (W - left - right) / (points.length - 1);
    let svg = '';
    for (let i = 0; i < 4; i++) {
      const v = min + (max - min) * (3 - i) / 3, yy = y(v);
      svg += '<line x1="' + left + '" y1="' + yy + '" x2="' + (W - right) + '" y2="' + yy + '" stroke="#e5e5e5"/>' +
        '<text x="' + (left - 8) + '" y="' + (yy + 4) + '" text-anchor="end" fill="#7b8d9b" font-size="10">' + esc(fmt(v, 1)) + '</text>';
    }
    const refs = points.map((p) => p.reference_range);
    const sameRange = refs.length && refs.every((r) => r && r.low != null && r.high != null &&
      r.low === refs[0].low && r.high === refs[0].high && r.source === refs[0].source);
    if (sameRange) {
      svg += '<rect x="' + left + '" y="' + y(refs[0].high) + '" width="' + (W - left - right) +
        '" height="' + (y(refs[0].low) - y(refs[0].high)) + '" fill="#e5f3ea" opacity=".9"/>';
    } else {
      points.forEach((p, i) => { const r = p.reference_range; if (r && r.low != null && r.high != null) {
        svg += '<line x1="' + x(i) + '" y1="' + y(r.low) + '" x2="' + x(i) + '" y2="' + y(r.high) + '" stroke="#91c8aa" stroke-width="10" opacity=".45"/>';
      }});
    }
    if (points.length > 1) svg += '<polyline points="' + points.map((p, i) => x(i) + ',' + y(p.value)).join(' ') +
      '" fill="none" stroke="currentColor" stroke-width="3" stroke-linejoin="round"/>';
    points.forEach((p, i) => {
      svg += '<circle cx="' + x(i) + '" cy="' + y(p.value) + '" r="5" fill="currentColor" stroke="white" stroke-width="2">' +
        '<title>' + esc(dateText(p.measured_at) + ': ' + fmt(p.value, 2) + ' ' + (trend.unit || '')) + '</title></circle>' +
        '<text x="' + x(i) + '" y="' + (H - 17) + '" text-anchor="middle" fill="#7b8d9b" font-size="9">' +
        esc(String(p.measured_at).slice(0, 10)) + '</text>';
    });
    $('siTrendChart').innerHTML = svg;
    let caption = allPoints.length + ' visit có ' + trend.label_vi + (trend.unit ? ' (' + trend.unit + ')' : '') + '. ';
    if (allPoints.length > points.length) caption += 'Biểu đồ hiển thị ' + points.length + ' lần gần nhất. ';
    if (trend.latest_change != null) caption += 'Thay đổi so với lần đo trước: ' + (trend.latest_change > 0 ? '+' : '') + fmt(trend.latest_change, 2) + '. ';
    if (refs.some(Boolean)) caption += 'Vùng/đoạn màu xanh lá: khoảng tham chiếu từ ' +
      Array.from(new Set(refs.filter(Boolean).map((r) => r.source))).join(', ') + '.';
    else caption += 'Chưa có khoảng tham chiếu đúng xét nghiệm và đơn vị.';
    $('siTrendCaption').textContent = caption;
  }
  function renderExplanation() {
    const data = state.assessment && state.assessment.explanation;
    if (!data || data.status !== 'completed') return;
    const i = state.horizon;
    const groups = (data.group_effects || []).slice().sort((a, b) => Math.abs(b.delta_probability[i]) - Math.abs(a.delta_probability[i]));
    const visits = (data.selected_visit_effects || []).slice().sort((a, b) => Math.abs(b.delta_probability[i]) - Math.abs(a.delta_probability[i]));
    const all = groups.concat(visits), max = Math.max(.01, ...all.map((item) => Math.abs(item.delta_probability[i])));
    function rows(items, label) {
      return '<div class="si-explain-block"><h3>' + esc(label) + '</h3>' + items.map((item) => {
        const delta = item.delta_probability[i] * 100;
        const name = item.name ? groupLabels[item.name] || item.name :
          'Visit ' + item.visit_index + ' · ' + dateText(item.discharge_time);
        return '<div class="si-effect' + (delta < 0 ? ' negative' : '') + '"><div class="si-effect-head"><b>' + esc(name) + '</b><span>' +
          (delta > 0 ? '+' : '') + esc(fmt(delta, 3)) + ' điểm %</span></div><div class="si-effect-track"><i style="width:' +
          Math.max(2, Math.abs(item.delta_probability[i]) / max * 100) + '%"></i></div></div>';
      }).join('') + '</div>';
    }
    const tokens = (data.note_attention_tokens || []).map((item) => '<span>' + esc(item.token) + '</span>').join('');
    const chunks = (data.note_attention_chunks || []).map((item) => '<span>Visit ' + esc(item.visit_index) + ', đoạn ' + esc(item.chunk_index) + '</span>').join('');
    $('siExplanation').innerHTML = '<div class="si-explain-grid">' + rows(groups, 'Nhóm dữ liệu') + rows(visits, 'Visit được chọn để thử bỏ') + '</div>' +
      (tokens ? '<h3 style="margin-top:14px">Token ghi chú được chú ý</h3><div class="si-token-list">' + tokens + '</div>' : '') +
      (chunks ? '<h3 style="margin-top:14px">Đoạn ghi chú được chú ý</h3><div class="si-token-list">' + chunks + '</div>' : '') +
      '<p class="si-explanation-note">' + esc(data.interpretation_vi || '') + ' ' + esc(data.token_note_vi || '') + '</p>';
    status('siExplainStatus', 'Đang xem giải thích cho horizon ' + state.assessment.prediction.horizons[i].horizon_days + ' ngày.', false);
  }
  function renderAssessment(data) {
    state.assessment = data; state.horizon = 0; state.trend = 0;
    $('siPublicationBar').hidden = !state.sharedEnabled;
    const published = data.publication && data.publication.status === 'published';
    $('siPublish').disabled = !!published;
    status('siPublishStatus', published ? 'Đã lưu kết quả đã duyệt vào hồ sơ.' : 'Duyệt kết quả rồi chọn lưu vào hồ sơ.', false);
    renderReview();
    $('siResults').classList.add('show');
    $('siResultTitle').textContent = 'Bệnh nhân ' + data.patient_id;
    $('siResultMeta').textContent = 'Dự đoán tại ' + dateText(data.index_time) + ' · Mã đánh giá ' + data.assessment_id;
    resultSummary(data); renderHorizons(); renderComparators(); renderTrend();
    $('siExplanation').innerHTML = '';
    status('siExplainStatus', data.explanation.status === 'completed' ? 'Đã có giải thích.' : 'Chọn “Tính giải thích” để phân tích sâu.', false);
    renderExplanation(); timeline(3);
    $('siResults').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  async function waitJob(jobId, onProgress) {
    for (let attempt = 0; attempt < 300; attempt++) {
      const job = await api('/v1/jobs/' + encodeURIComponent(jobId));
      onProgress(job);
      if (job.status === 'completed') return job;
      if (job.status === 'failed') throw new Error(job.error || 'Job thất bại.');
      await new Promise((resolve) => setTimeout(resolve, 2000));
    }
    throw new Error('Job vẫn đang xử lý. Mã job: ' + jobId + '. Có thể kiểm tra lại qua API.');
  }
  async function analyze() {
    const button = $('siAnalyze');
    try {
      const body = collectRequest();
      button.disabled = true; timeline(2);
      status('siManualStatus', 'Đang suy luận và lưu đánh giá…', false);
      const result = await api('/v1/assessments', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      status('siManualStatus', 'Đã lưu đánh giá ' + result.assessment_id + '.', false);
      renderAssessment(result);
    } catch (error) {
      timeline(1); status('siManualStatus', error.message, true);
    } finally { button.disabled = false; }
  }
  async function upload() {
    const file = $('siFile').files[0];
    if (!file) return;
    const button = $('siUpload');
    try {
      button.disabled = true; timeline(2);
      status('siUploadStatus', 'Đang kiểm tra file…', false);
      const body = new FormData(); body.append('file', file);
      const queued = await api('/v1/assessments/file', { method: 'POST', body: body });
      const job = await waitJob(queued.job_id, (progress) => {
        const result = progress.result_json || {};
        status('siUploadStatus', 'Đang xử lý ' + (result.processed || 0) + '/' + queued.total + ' bệnh nhân…', false);
      });
      const result = job.result_json || {}, ids = result.assessment_ids || [], errors = result.errors || [];
      status('siUploadStatus', 'Hoàn thành: ' + ids.length + ' đánh giá; ' + errors.length + ' lỗi.', errors.length > 0);
      $('siImportResults').innerHTML = ids.map((id, i) => '<button type="button" data-assessment="' + esc(id) + '">Xem đánh giá ' + (i + 1) + '</button>').join('') +
        errors.slice(0, 10).map((item) => '<span>Record ' + (item.record_index + 1) + ': ' + esc(item.message) + '</span>').join('');
      if (ids.length) renderAssessment(await api('/v1/assessments/' + encodeURIComponent(ids[0])));
      else timeline(1);
    } catch (error) { timeline(1); status('siUploadStatus', error.message, true); }
    finally { button.disabled = false; }
  }
  async function explain() {
    if (!state.assessment) return;
    const button = $('siExplain');
    try {
      button.disabled = true;
      status('siExplainStatus', 'Đang xếp hàng phân tích giải thích…', false);
      const queued = await api('/v1/assessments/' + encodeURIComponent(state.assessment.assessment_id) + '/explanation', { method: 'POST' });
      if (queued.job_id) {
        await waitJob(queued.job_id, () => status('siExplainStatus', 'Đang thử bỏ dữ liệu và tính lại xác suất…', false));
      }
      const fresh = await api('/v1/assessments/' + encodeURIComponent(state.assessment.assessment_id));
      state.assessment = fresh; renderExplanation();
    } catch (error) { status('siExplainStatus', error.message, true); }
    finally { button.disabled = false; }
  }
  async function init() {
    $('siIndexTime').addEventListener('input', () => {
      $('siIndexTime').removeAttribute('aria-invalid');
      if ($('siRecordStatus').classList.contains('error')) status('siRecordStatus', '', false);
    });
    $('siRecordFind').addEventListener('click', findRecords);
    $('siRecordLoad').addEventListener('click', loadRecord);
    $('siRecordPredict').addEventListener('click', predictRecord);
    $('siRecordPatient').addEventListener('change', syncPatientSelection);
    $('siPublish').addEventListener('click', publishAssessment);
    $('siSchemaLink').href = API_BASE + '/v1/schema';
    $('siAddVisit').addEventListener('click', () => addVisit());
    $('siResetReview').addEventListener('click', () => { renderReview(); });
    $('siVisits').addEventListener('click', (event) => {
      const target = event.target.closest('button');
      if (!target) return;
      if (target.classList.contains('si-add-lab')) addLab(target.closest('.si-visit'));
      if (target.classList.contains('si-remove-lab')) target.closest('.si-lab-row').remove();
      if (target.classList.contains('si-remove-visit')) target.closest('.si-visit').remove();
      if (target.classList.contains('si-toggle-visit')) toggleVisit(target.closest('.si-visit'), target.getAttribute('aria-expanded') !== 'true');
    });
    $('siVisits').addEventListener('change', (event) => {
      updateVisitCaption(event.target.closest('.si-visit'));
      if (!event.target.classList.contains('si-lab-name')) return;
      const lab = (state.schema && state.schema.labs || []).find((item) => item.name === event.target.value);
      event.target.closest('.si-lab-row').querySelector('.si-lab-unit').value = lab ? lab.unit : '';
    });
    $('siAnalyze').addEventListener('click', analyze);
    $('siChooseFile').addEventListener('click', () => $('siFile').click());
    $('siChooseFile').addEventListener('dragover', event => { event.preventDefault(); $('siChooseFile').classList.add('is-dragover'); });
    $('siChooseFile').addEventListener('dragleave', () => $('siChooseFile').classList.remove('is-dragover'));
    $('siChooseFile').addEventListener('drop', event => {
      event.preventDefault(); $('siChooseFile').classList.remove('is-dragover');
      if (!event.dataTransfer.files.length) return;
      $('siFile').files = event.dataTransfer.files;
      $('siFile').dispatchEvent(new Event('change'));
    });
    $('siFile').addEventListener('change', () => {
      const file = $('siFile').files[0]; $('siUpload').disabled = !file;
      status('siUploadStatus', file ? 'Đã chọn ' + file.name : '', false);
    });
    $('siUpload').addEventListener('click', upload);
    $('siHorizons').addEventListener('click', (event) => {
      const target = event.target.closest('[data-horizon]');
      if (target) { state.horizon = Number(target.dataset.horizon); renderHorizons(); }
    });
    $('siTrendSelect').addEventListener('change', () => { state.trend = Number($('siTrendSelect').value); renderTrend(); });
    $('siExplain').addEventListener('click', explain);
    $('siImportResults').addEventListener('click', async (event) => {
      const target = event.target.closest('[data-assessment]');
      if (target) {
        try { renderAssessment(await api('/v1/assessments/' + encodeURIComponent(target.dataset.assessment))); }
        catch (error) { status('siUploadStatus', error.message, true); }
      }
    });
    $('siCopyId').addEventListener('click', async () => {
      if (state.assessment) {
        try { await navigator.clipboard.writeText(state.assessment.assessment_id); $('siCopyId').textContent = 'Đã sao chép'; }
        catch (_) { $('siCopyId').textContent = state.assessment.assessment_id; }
      }
    });
    try {
      state.schema = await api('/v1/schema');
      $('siApiIndicator').textContent = 'Đã kết nối';
      $('siApiIndicator').classList.add('ok');
    } catch (error) {
      $('siApiIndicator').textContent = 'Chưa kết nối';
      $('siApiIndicator').title = error.message;
      $('siApiIndicator').classList.add('bad');
    }
    addVisit();
    try {
      const integration = await api('/v1/melidata/status');
      state.sharedEnabled = !!integration.enabled;
      $('siRecordSource').hidden = !state.sharedEnabled;
      $('siRecordControls').hidden = !state.sharedEnabled;
      if (state.sharedEnabled) $('siRecordFields').appendChild($('siIndexTimeField'));
    } catch (_) { $('siRecordSource').hidden = true; $('siRecordControls').hidden = true; }
  }
  document.addEventListener('DOMContentLoaded', init);
})();
