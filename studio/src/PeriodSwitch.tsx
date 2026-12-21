import { tr } from './i18n.ts'
import { SelectField } from './ui.tsx'
import { CalendarDays } from 'lucide-react'
import { dateWindows, rangeLabel, rangeText, type RunView as Run } from './model.ts'
import { SegmentedSwitch } from './prism/shared/SegmentedSwitch'

export function PeriodSwitch({
  run,
  index,
  change,
}: {
  run: Run
  index: number
  change: (index: number) => void
}) {
  if (!run.extraResults?.length) return null
  const windows = dateWindows(run.config)
  return (
    <div className="period-switch">
      {windows.length <= 5 ? (
        <SegmentedSwitch
          label={tr('查看回测时段')}
          className="period-segments"
          options={windows.map((r, i) => ({
            value: String(i),
            label: rangeLabel(i),
            name: tr('{0}，{1}', rangeLabel(i), rangeText(r)),
          }))}
          value={String(index)}
          onChange={(v) => change(+v)}
        />
      ) : (
        <div className="period-select">
          <CalendarDays size={15} />
          <SelectField
            className="label-hidden"
            label={tr('查看回测时段')}
            value={String(index)}
            onValueChange={(v) => change(+v)}
            options={windows.map((r, i) => ({
              value: String(i),
              label: rangeLabel(i) + '　' + rangeText(r),
            }))}
          />
        </div>
      )}
      <span className="period-readout" role="status">
        {windows.length <= 5 && <span>{rangeText(windows[index])}</span>}
        {tr('{0} 个结算日', run.dates.length)}
      </span>
    </div>
  )
}
