import { datasetName } from './display.ts'
import { tr } from './i18n.ts'
import { api, type Dataset } from './model.ts'
import { ConfirmDelete } from './ui.tsx'

export const canDeleteDataset = (data: Dataset) => /^csv-[0-9a-f]{20}$/.test(data.id)

export function DatasetDelete({
  source,
  references,
  close,
  removed,
  confirmLabel,
}: {
  source: Dataset
  references: number
  close: () => void
  removed: (datasets: Dataset[]) => void
  confirmLabel?: string
}) {
  return (
    <ConfirmDelete
      title={tr('删除数据集')}
      detail={
        source.custom
          ? tr('将永久删除自建数据集“{0}”。个股库和其他数据集不受影响。', datasetName(source))
          : tr('将永久删除“{0}”的本机行情副本。原始文件和历史回测报告会保留。', datasetName(source))
      }
      confirmLabel={confirmLabel}
      close={close}
      remove={async () =>
        removed(await api<Dataset[]>('datasets/remove', { id: source.id, revision: source.revision }))
      }
    >
      <div className="delete-dataset-info">
        <strong>{tr('{0} 个标的 · 日线', source.count)}</strong>
        {source.days > 0 && <span>{tr('{0} 至 {1}', source.start, source.end)}</span>}
        <code>{source.id}</code>
      </div>
      <p>{tr('删除本机行情会保留远端副本。如需一并删除，请先在「行情预同步」中清除副本。')}</p>
      {references > 0 && (
        <p className="delete-references">
          {tr('此浏览器中有 {0} 份策略草稿引用这份行情。再次回测前需重新导入或选择其他行情。', references)}
        </p>
      )}
    </ConfirmDelete>
  )
}
