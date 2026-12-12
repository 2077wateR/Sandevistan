import type { GPU } from './model.ts'
import { Alert } from './prism/shared/arc/free/alert/alert'
import './prism/shared/arc/free/foundation.css'

export default function ProbeNotice({ gpu }: { gpu: GPU }) {
  return (
    <div className="arc-ui probe-notice">
      <Alert
        tone={gpu.projectIssue ? 'warning' : 'info'}
        title={
          gpu.projectIssue ? '回测环境尚未就绪' : gpu.usePackage ? '回测时自动准备运行包' : '实时监控暂不可用'
        }
      >
        {gpu.projectIssue && <span>{gpu.projectIssue}</span>}
        {gpu.usePackage && (
          <span>检测未写入文件。确认回测后，工作台会在远端用户目录校验并按需创建运行包。</span>
        )}
        {gpu.probeWarning && <span>{gpu.probeWarning}</span>}
      </Alert>
    </div>
  )
}
