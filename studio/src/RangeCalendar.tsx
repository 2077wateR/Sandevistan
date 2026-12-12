import { useRef } from 'react'
import { DateRangePicker } from './prism/shared/arc/free/date-range-picker/date-range-picker'
import './prism/shared/arc/free/foundation.css'
import { splitRange, type Dataset, type DateWindow } from './model.ts'

// Prism accepts Date instances in the viewer's local calendar. Never parse YYYY-MM-DD as UTC.
function localDay(text: string) {
  const [year, month, day] = text.split('-').map(Number)
  return new Date(year, month - 1, day)
}

function isoDay(date: Date) {
  return [
    String(date.getFullYear()).padStart(4, '0'),
    String(date.getMonth() + 1).padStart(2, '0'),
    String(date.getDate()).padStart(2, '0'),
  ].join('-')
}

const calendarRange = ({ start, end }: DateWindow) => ({ start: localDay(start), end: localDay(end) })

export default function RangeCalendar({
  name,
  value,
  source,
  change,
}: {
  name: string
  value: DateWindow
  source: Dataset
  change: (range: DateWindow) => void
}) {
  const scope = useRef<HTMLDivElement>(null)
  const years = splitRange(source, 'year')
    .filter((r) => r.start < r.end)
    .slice(-8)
    .reverse()
  return (
    <div className="arc-ui period-calendar" ref={scope}>
      <DateRangePicker
        className="period-picker"
        value={value.start && value.end && value.start <= value.end ? calendarRange(value) : null}
        onChange={(r) => change({ start: isoDay(r.start), end: isoDay(r.end) })}
        label={name + '日期范围'}
        placeholder="选择起止日期"
        minDate={localDay(source.start)}
        maxDate={localDay(source.end)}
        locale="zh-CN"
        weekStartsOn={1}
        months="auto"
        boundary={() => scope.current?.closest('.modal-body') ?? null}
        presets={years.map((r) => ({ label: r.start.slice(0, 4) + ' 年', range: () => calendarRange(r) }))}
      />
    </div>
  )
}
