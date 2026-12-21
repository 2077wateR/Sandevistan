import { serviceText } from './serviceText.ts'
import { tr } from './i18n.ts'
import type { GPU } from './model.ts'
import { Alert } from './prism/shared/arc/free/alert/alert'
import './prism/shared/arc/free/foundation.css'

export default function ProbeNotice({ gpu }: { gpu: GPU }) {
  return (
    <div className="arc-ui probe-notice">
      <Alert
        tone={gpu.projectIssue ? 'warning' : 'info'}
        title={gpu.projectIssue ? tr('回测环境尚未就绪') : tr('实时监控暂不可用')}
      >
        {gpu.projectIssue && <span>{serviceText(gpu.projectIssue)}</span>}
        {gpu.probeWarning && <span>{serviceText(gpu.probeWarning)}</span>}
      </Alert>
    </div>
  )
}
