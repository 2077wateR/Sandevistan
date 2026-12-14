// Keep the accessible controls in the same language as the calendar. Dates
// themselves are still formatted by the caller's Intl.DateTimeFormat.
const english = {
  previous: "Previous month", next: "Next month", today: "Today",
  calendar: (label: string) => label + " calendar",
  clear: "Clear", select: "Select a date", choose: "Choose a day",
  selected: (date: string) => "Selected " + date,
  range: "Date range", selectRange: "Select dates", presets: "Presets",
  presetLabels: {} as Record<string, string>,
  empty: "No dates", pickEnd: "Pick an end date", cancel: "Cancel", apply: "Apply",
  start: (date: string) => "Start " + date + ". Choose an end date.",
  end: (date: string) => "End " + date + ". Choose a start date.",
  pickStart: "Pick a start date", editStart: "Edit start date", editEnd: "Edit end date",
  jump: (label: string) => "Go to " + label + " and keep the selected date",
  days: (count: number) => count + (count === 1 ? " day" : " days"),
};

const simplifiedChinese: typeof english = {
  previous: "上个月", next: "下个月", today: "今天",
  calendar: label => label + "日历",
  clear: "清空", select: "选择日期", choose: "请选择一天",
  selected: date => "已选 " + date,
  range: "日期范围", selectRange: "选择日期范围", presets: "快捷日期",
  presetLabels: {
    Today: "今天", Yesterday: "昨天", "Last 7 days": "近 7 天", "Last 30 days": "近 30 天",
    "This month": "本月至今", "Last month": "上个月", "This quarter": "本季度至今", "Year to date": "今年至今",
  },
  empty: "尚未选择日期", pickEnd: "请选择结束日期", cancel: "取消", apply: "应用",
  start: date => "开始日期为 " + date + "。请选择结束日期。",
  end: date => "结束日期为 " + date + "。请选择开始日期。",
  pickStart: "请选择开始日期", editStart: "修改开始日期", editEnd: "修改结束日期",
  jump: label => "跳到 " + label + "，保留已选日期",
  days: count => count + " 天",
};

const korean: typeof english = {
  previous: "이전 달", next: "다음 달", today: "오늘",
  calendar: label => label + " 달력",
  clear: "지우기", select: "날짜 선택", choose: "날짜를 선택하세요",
  selected: date => date + " 선택됨",
  range: "날짜 범위", selectRange: "날짜 범위 선택", presets: "빠른 선택",
  presetLabels: {
    Today: "오늘", Yesterday: "어제", "Last 7 days": "최근 7일", "Last 30 days": "최근 30일",
    "This month": "이번 달", "Last month": "지난달", "This quarter": "이번 분기", "Year to date": "올해",
  },
  empty: "선택한 날짜 없음", pickEnd: "종료일을 선택하세요", cancel: "취소", apply: "적용",
  start: date => "시작일은 " + date + "입니다. 종료일을 선택하세요.",
  end: date => "종료일은 " + date + "입니다. 시작일을 선택하세요.",
  pickStart: "시작일을 선택하세요", editStart: "시작일 수정", editEnd: "종료일 수정",
  jump: label => "선택한 날짜를 유지하고 " + label + "(으)로 이동",
  days: count => count + "일",
};

const japanese: typeof english = {
  previous: "前の月", next: "次の月", today: "今日",
  calendar: label => label + "のカレンダー",
  clear: "クリア", select: "日付を選択", choose: "日付を選択してください",
  selected: date => date + " を選択中",
  range: "日付範囲", selectRange: "日付範囲を選択", presets: "クイック選択",
  presetLabels: {
    Today: "今日", Yesterday: "昨日", "Last 7 days": "直近 7 日間", "Last 30 days": "直近 30 日間",
    "This month": "今月", "Last month": "先月", "This quarter": "今四半期", "Year to date": "今年",
  },
  empty: "日付未選択", pickEnd: "終了日を選択してください", cancel: "キャンセル", apply: "適用",
  start: date => "開始日は " + date + " です。終了日を選択してください。",
  end: date => "終了日は " + date + " です。開始日を選択してください。",
  pickStart: "開始日を選択してください", editStart: "開始日を変更", editEnd: "終了日を変更",
  jump: label => "選択した日付を保持して" + label + "に移動",
  days: count => count + " 日間",
};

export function calendarText(locale: string) {
  if (/^ko(?:-|$)/i.test(locale)) return korean;
  if (/^ja(?:-|$)/i.test(locale)) return japanese;
  return /^zh(?:$|-(?:Hans|CN|SG)(?:-|$))/i.test(locale) ? simplifiedChinese : english;
}
