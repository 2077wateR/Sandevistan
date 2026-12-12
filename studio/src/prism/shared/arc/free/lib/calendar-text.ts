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
  days: count => count + " 天",
};

export function calendarText(locale: string) {
  return /^zh(?:$|-(?:Hans|CN|SG)(?:-|$))/i.test(locale) ? simplifiedChinese : english;
}
