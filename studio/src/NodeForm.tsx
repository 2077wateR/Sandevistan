import { tr } from './i18n.ts'
import { Button } from './prism/shared/arc/free/button/button'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { useId, useRef, useState, type FormEvent } from 'react'
import { LockKeyhole, Server } from 'lucide-react'
import { api, autoPrepare, message, needsPassword, nodePlatform, type NodeConfig } from './model.ts'
import { Modal, Actions } from './ui.tsx'
import { ValidatedField, validateFields } from './ValidatedField.tsx'
import { SegmentedSwitch } from './prism/shared/SegmentedSwitch'
import { Checkbox } from './prism/shared/arc/free/checkbox/checkbox'
import { PasswordField } from './prism/shared/arc/free/password-field/password-field'
import './prism/shared/arc/free/foundation.css'

const platformOptions = [
  { value: 'linux', label: 'Linux' },
  { value: 'windows', label: 'Windows' },
] as const

export default function NodeForm({
  node,
  close,
  saved,
}: {
  node?: NodeConfig
  close: () => void
  saved: (nodes: NodeConfig[], changedId?: string) => void
}) {
  const authOptions = [
    { value: 'key', label: tr('SSH 密钥') },
    { value: 'password', label: tr('密码登录') },
  ] as const
  const runtimeOptions = [
    { value: 'auto', label: tr('自动准备') },
    { value: 'project', label: tr('已有项目') },
  ] as const
  const hintId = useId()
  const [auth, setAuth] = useState<NodeConfig['auth']>(node?.auth ?? 'key')
  const [remember, setRemember] = useState(node?.rememberPassword ?? true)
  const [runtime, setRuntime] = useState<'auto' | 'project'>(!node || autoPrepare(node) ? 'auto' : 'project')
  const [root, setRoot] = useState(node?.root ?? '')
  const [platform, setPlatform] = useState(node ? nodePlatform(node) : 'linux')
  const auto = runtime === 'auto'
  const existing = node && autoPrepare(node) && platform === 'linux' ? node.root : ''
  const [host, setHost] = useState(node?.host ?? '')
  const [port, setPort] = useState(String(node?.port ?? 22))
  const sameAddress = node?.host === host && node.port === Number(port)
  const retain = sameAddress && node.hasPassword
  const alert = useRef<HTMLDivElement>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    if (busy || !validateFields(e.currentTarget)) return
    const values = new FormData(e.currentTarget)
    const password = auth === 'password' ? values.get('password') || undefined : undefined
    setError('')
    setBusy(true)
    try {
      const nodes = await api<NodeConfig[]>('nodes', {
        id: node?.id,
        name: values.get('name'),
        host,
        port: Number(port),
        root: auto ? existing : root.trim(),
        autoPrepare: auto,
        platform: auto && (platform === 'windows' || node?.platform) ? platform : undefined,
        auth,
        rememberPassword: auth === 'password' ? remember : undefined,
        password,
      })
      saved(nodes, password ? node?.id : undefined)
    } catch (error) {
      setError(message(error))
      requestAnimationFrame(() => alert.current?.focus())
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal
      title={node ? tr('编辑远程节点') : tr('添加远程 GPU')}
      icon={Server}
      close={close}
      style="node-editor"
    >
      <form
        noValidate
        method="post"
        action="/api/nodes"
        aria-label={tr('远程节点配置')}
        onSubmit={submit}
        onInput={() => setError('')}
      >
        <div className="modal-body">
          <ValidatedField label={tr('节点名称')}>
            <Input
              data-focus={!node || !needsPassword(node) ? '' : undefined}
              required
              pattern=".*\S.*"
              maxLength={40}
              placeholder={tr('例如，研究服务器')}
              name="name"
              defaultValue={node?.name}
            />
          </ValidatedField>
          <div className="fields host">
            <ValidatedField label={tr('SSH 主机')}>
              <Input
                required
                pattern=".*\S.*"
                autoComplete="section-ssh username"
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                name="host"
                value={host}
                onChange={(e) => setHost(e.target.value)}
                placeholder={tr('user@host 或 SSH 别名')}
              />
            </ValidatedField>
            <ValidatedField label={tr('端口')}>
              <Input
                required
                type="number"
                min={1}
                max={65535}
                name="port"
                value={port}
                onChange={(e) => setPort(e.target.value)}
              />
            </ValidatedField>
          </div>
          <div className="field node-auth">
            <span aria-hidden="true">{tr('认证方式')}</span>
            <SegmentedSwitch
              label={tr('认证方式')}
              options={authOptions}
              value={auth}
              onChange={setAuth}
              className="auth-switch"
            />
          </div>
          {auth === 'password' && (
            <div className="arc-ui node-password">
              <ValidatedField key={host + ':' + port} label={tr('SSH 密码')}>
                <PasswordField
                  externalLabel
                  name="password"
                  label={tr('SSH 密码')}
                  data-focus={node && needsPassword(node) ? '' : undefined}
                  autoComplete="section-ssh current-password"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  className="ssh-input"
                  aria-describedby={hintId}
                  required={!retain}
                  placeholder={retain ? tr('留空沿用当前密码') : tr('请输入远程账号的登录密码')}
                  messages={{ showPassword: tr('显示密码'), hidePassword: tr('隐藏密码') }}
                />
              </ValidatedField>
              <p className="subtle" id={hintId}>
                {retain
                  ? tr('留空沿用当前密码，填写后替换。')
                  : node?.hasPassword
                    ? tr('账号、主机或端口已更改，请重新填写密码。')
                    : node?.rememberPassword
                      ? tr('无法读取已保存的密码，请解锁本机凭据库后刷新，或重新填写。')
                      : tr('请填写远程账号的登录密码。')}
              </p>
              <Checkbox
                label={tr('在本机记住密码')}
                checked={remember}
                onCheckedChange={(value) => setRemember(value === true)}
                description={
                  remember
                    ? tr('由操作系统保护，重启工作台后仍可使用。')
                    : node?.rememberPassword
                      ? tr('保存后移除已记住的密码，仅本次使用。')
                      : tr('仅本次使用，重启工作台后需重新填写。')
                }
              />
            </div>
          )}
          <div className="field node-auth">
            <span aria-hidden="true">{tr('回测环境')}</span>
            <SegmentedSwitch
              label={tr('回测环境')}
              options={runtimeOptions}
              value={runtime}
              onChange={setRuntime}
              className="auth-switch"
            />
          </div>
          {auto ? (
            <>
              <div className="field node-auth">
                <span aria-hidden="true">{tr('远端系统')}</span>
                <SegmentedSwitch
                  label={tr('远端系统')}
                  options={platformOptions}
                  value={platform}
                  onChange={setPlatform}
                  className="auth-switch"
                />
              </div>
              <p className="subtle">
                {platform === 'windows' ? (
                  tr(
                    '原生 Windows x64 需启用 OpenSSH，默认终端为 cmd.exe，并提供 PowerShell 5.1。无需安装 WSL 或远端 Python。',
                  )
                ) : existing ? (
                  <>{tr('优先使用 {0}，缺少环境时启用轻量运行包。', existing)}</>
                ) : (
                  tr('Linux 节点无需预装项目。')
                )}
                {tr('确认回测后，本机 GPU 准备行情，远端用户目录按需保存运行包。')}
              </p>
            </>
          ) : (
            <>
              <ValidatedField label={tr('远端项目目录')}>
                <Input
                  required
                  pattern=".*\S.*"
                  name="root"
                  maxLength={256}
                  value={root}
                  onChange={(e) => setRoot(e.target.value)}
                  placeholder={tr('例如 /home/user/Sandevistan 或 D:\\Sandevistan')}
                />
              </ValidatedField>
              <p className="subtle">
                {tr('节点需有同版 Studio、.venv 和同名行情数据。此模式不会创建运行包。')}
              </p>
            </>
          )}
          <div className="notice">
            <LockKeyhole size={17} />
            <div>
              {auth === 'key' &&
                (node?.hasPassword || node?.rememberPassword) &&
                tr('保存后将清除此节点的密码。')}
              {tr('保存不会自动连接。检测显卡只读，连接时校验 SSH 主机指纹。')}
            </div>
          </div>
          {error && (
            <div className="error-text" role="alert" ref={alert} tabIndex={-1}>
              {error}
            </div>
          )}
        </div>
        <Actions close={close}>
          <Button
            variant="primary"
            className="arc-ui studio-control button primary"
            disabled={busy}
            loading={busy}
            type="submit"
          >
            {tr('保存节点')}
          </Button>
        </Actions>
      </form>
    </Modal>
  )
}
