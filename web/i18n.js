// Minimal UI translations. English is the default markup; /api/config `language` selects another table.
const I18N = {
  en: {
    "subtitle": "Low-Light Privacy-Preserving Audience Analytics",
    "tab.dashboard": "Operator Dashboard",
    "tab.billboard": "Smart Billboard",
    "panel.preview": "Live Anonymized Edge Preview",
    "panel.demographics": "Active Demographics Breakdown",
    "panel.ads": "Ad Decision Engine",
    "perf.title": "Performance & Frameline",
    "perf.cur": "Now",
    "perf.avg": "Avg",
    "perf.low1": "1% Low",
    "perf.hint": "Frametime (ms) · lower & flatter = smoother",
    "demo.age": "Age Buckets",
    "demo.gender": "Gender",
    "kpi.active": "Active Viewers",
    "kpi.unique": "Unique Visitors",
    "kpi.dwell": "Avg Dwell Time",
    "kpi.attention": "Attention Rate",
    "ctl.privacy": "Privacy Blur (Default ON)",
    "ctl.enhancer": "Enhancer Mode",
    "ctl.cooldown": "Ad Cooldown (s)",
    "btn.stop": "Stop Camera",
    "btn.fullscreen": "Fullscreen",
    "privacy.on": "Zero-Storage · Blur ON",
    "privacy.off": "Zero-Storage · Blur OFF",
    "lum.low": "(LOW LIGHT)",
    "lum.normal": "(NORMAL)",
    "health.ok": "Signal OK",
    "health.degraded": "Signal degraded",
    "health.unreliable": "Signal unreliable",
    "bucket.child": "child",
    "bucket.teen": "teen",
    "bucket.young_adult": "young_adult",
    "bucket.adult": "adult",
    "bucket.senior": "senior",
    "bucket.unknown": "unknown",
    "gender.female": "female",
    "gender.male": "male",
    "gender.unknown": "unknown",
  },
  vi: {
    "subtitle": "Phân tích khán giả trong điều kiện thiếu sáng, bảo vệ quyền riêng tư",
    "tab.dashboard": "Bảng điều khiển",
    "tab.billboard": "Biển quảng cáo thông minh",
    "panel.preview": "Xem trực tiếp (đã ẩn danh)",
    "panel.demographics": "Phân bố nhân khẩu học",
    "panel.ads": "Bộ chọn quảng cáo",
    "perf.title": "Hiệu năng & Frameline",
    "perf.cur": "Hiện tại",
    "perf.avg": "TB",
    "perf.low1": "1% Low",
    "perf.hint": "Frametime (ms) · càng thấp & phẳng càng mượt",
    "demo.age": "Nhóm tuổi",
    "demo.gender": "Giới tính",
    "kpi.active": "Người đang xem",
    "kpi.unique": "Lượt khách",
    "kpi.dwell": "Thời gian dừng TB",
    "kpi.attention": "Tỷ lệ chú ý",
    "ctl.privacy": "Làm mờ khuôn mặt (mặc định BẬT)",
    "ctl.enhancer": "Chế độ tăng sáng",
    "ctl.cooldown": "Thời gian giữ quảng cáo (giây)",
    "btn.stop": "Dừng camera",
    "btn.fullscreen": "Toàn màn hình",
    "privacy.on": "Không lưu trữ · Làm mờ BẬT",
    "privacy.off": "Không lưu trữ · Làm mờ TẮT",
    "lum.low": "(THIẾU SÁNG)",
    "lum.normal": "(BÌNH THƯỜNG)",
    "health.ok": "Tín hiệu tốt",
    "health.degraded": "Tín hiệu suy giảm",
    "health.unreliable": "Tín hiệu không tin cậy",
    "bucket.child": "Trẻ em",
    "bucket.teen": "Thiếu niên",
    "bucket.young_adult": "Thanh niên",
    "bucket.adult": "Trung niên",
    "bucket.senior": "Người cao tuổi",
    "bucket.unknown": "Không xác định",
    "gender.female": "Nữ",
    "gender.male": "Nam",
    "gender.unknown": "Không xác định",
  },
};

let LANG = "en";

// Named `tr` (not `t`): updateTelemetry(t) in app.js shadows `t`.
function tr(key) {
  return (I18N[LANG] && I18N[LANG][key]) || I18N.en[key] || key;
}

function setLanguage(lang) {
  LANG = I18N[lang] ? lang : "en";
  document.documentElement.lang = LANG;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = tr(el.dataset.i18n);
  });
}
