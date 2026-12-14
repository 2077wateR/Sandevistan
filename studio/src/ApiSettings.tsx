import { serviceText } from './serviceText.ts'
import { tr } from './i18n.ts'
import { Button } from './prism/shared/arc/free/button/button'
import { PasswordField } from './prism/shared/arc/free/password-field/password-field'
import { Input } from './prism/shared/dashboardcn/primitives/input'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import {
  CheckCircle2,
  CircleAlert,
  List,
  LoaderCircle,
  LockKeyhole,
  Pencil,
  PlugZap,
  Server,
  Settings2,
  Trash2,
} from 'lucide-react'
import { api, message, type AiOptions } from './model.ts'
import { Actions, SelectField, Loading, Modal } from './ui.tsx'

type Props = {
  close: (latest?: AiOptions) => void
  saved: (options: AiOptions, useApi: boolean) => void
}
type Action = 'models' | 'test' | 'save' | 'reset'
type Field = 'baseUrl' | 'model' | 'key'
type Feedback = { text: string; bad?: boolean; field?: Field }

function endpoint(value: string) {
  return value
    .trim()
    .replace(/\/+$/, '')
    .replace(/\/chat\/completions$/, '')
    .replace(/\/+$/, '')
}

function checkAddress(value: string) {
  try {
    const address = new URL(value)
    if (address.username || address.password || /[?#\s\\]/.test(value)) {
      return tr('地址中不能包含账号、密钥、空格或查询参数。')
    }
    if (
      address.protocol === 'https:' ||
      (address.protocol === 'http:' && ['127.0.0.1', 'localhost', '[::1]'].includes(address.hostname))
    )
      return ''
    return tr('请使用 HTTPS 地址，只有本机回环地址可使用 HTTP。')
  } catch {
    return tr('请填写完整的 API 服务地址，包含 https:// 或 http://。')
  }
}

// Fetch on open so changes from another tab are visible without refreshing the report.
export function ApiSettings({ close, saved }: Props) {
  const [initial, setInitial] = useState<AiOptions>()
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    api<AiOptions>('assistant/settings', undefined, controller.signal)
      .then(setInitial)
      .catch((e) => {
        if (!controller.signal.aborted) setError(message(e))
      })
    return () => controller.abort()
  }, [])
  if (!initial)
    return (
      <Modal title={tr('API 设置')} icon={Settings2} close={() => close()}>
        <div className="modal-body">
          {error ? (
            <p role="alert" className="error-text">
              {error}
            </p>
          ) : (
            <Loading label={tr('正在读取本机设置')} />
          )}
        </div>
      </Modal>
    )
  return <SettingsForm initial={initial} close={close} saved={saved} />
}

function SettingsForm({ initial, close, saved }: Props & { initial: AiOptions }) {
  const [baseUrl, setBase] = useState(initial.baseUrl)
  const [model, setModel] = useState(initial.model)
  const [key, setKey] = useState('')
  const [visible, reveal] = useState(false)
  const [removeKey, remove] = useState(false)
  const [keyCleared, setKeyCleared] = useState(false)
  const [models, setModels] = useState<string[]>([])
  const [busy, setBusy] = useState<Action>()
  const [feedback, setFeedback] = useState<Feedback | undefined>(
    initial.error ? { text: serviceText(initial.error), bad: true } : undefined,
  )
  const [confirm, setConfirm] = useState(false)
  const form = useRef<HTMLFormElement>(null)
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [])

  const address = endpoint(baseUrl)
  const sameEndpoint = address === initial.baseUrl
  const retain = initial.hasKey && sameEndpoint && !removeKey && !key.trim()
  const saving = busy === 'save' || busy === 'reset'
  const invalid = (field: Field) => feedback?.field === field
  const editService = () => {
    setFeedback(undefined)
    setModels([])
  }
  const fail = (field: Field, text: string) => {
    setFeedback({ text, bad: true, field })
    const input =
      field === 'model' ? form.current?.querySelector('#api-model') : form.current?.elements.namedItem(field)
    if (input instanceof HTMLElement) input.focus()
  }
  async function run(action: Action) {
    if (request.current) return
    if (action !== 'reset') {
      const error = checkAddress(baseUrl.trim())
      if (error) return fail('baseUrl', error)
      if (!/^[!-~]*$/.test(key.trim())) return fail('key', tr('请直接填写密钥，不要包含空格或 Bearer 前缀。'))
      if (action !== 'models' && !model.trim()) return fail('model', tr('请填写模型 ID，或从服务获取模型。'))
    }
    const controller = new AbortController()
    request.current = controller
    const { signal } = controller
    const data = {
      version: initial.version,
      baseUrl: baseUrl.trim(),
      model: model.trim(),
      key: retain ? undefined : key.trim(),
    }
    setBusy(action)
    reveal(false)
    setFeedback(undefined)
    try {
      if (action === 'models') {
        const result = await api<{ models: string[] }>('assistant/models', data, signal)
        setModels(result.models)
        setFeedback({ text: tr('已获取 {0} 个模型，请选择模型 ID。', result.models.length) })
      } else if (action === 'test') {
        const result = await api<{ latencyMs: number }>('assistant/test', data, signal)
        setFeedback({ text: tr('连接成功 · {0} ms，模型已响应。', result.latencyMs) })
      } else {
        const result =
          action === 'save'
            ? await api<AiOptions>('assistant/settings', data, signal)
            : await api<AiOptions>('assistant/settings/reset', { version: initial.version }, signal)
        saved(result, action === 'save')
      }
    } catch (e) {
      if (!signal.aborted) setFeedback({ text: message(e), bad: true })
    } finally {
      request.current = null
      if (!signal.aborted) setBusy(undefined)
    }
  }
  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    void run('save')
  }
  function toggleConfirm(show: boolean) {
    setFeedback(undefined)
    reveal(false)
    setConfirm(show)
  }
  const result = (
    <div
      className={'api-result' + (feedback?.bad ? ' error-text' : '')}
      id="api-result"
      role={feedback?.bad ? 'alert' : 'status'}
    >
      {feedback && (
        <>
          {feedback.bad ? <CircleAlert size={16} /> : <CheckCircle2 size={16} />}
          {feedback.text}
        </>
      )}
    </div>
  )
  if (confirm)
    return (
      <Modal
        key="confirm"
        title={tr('移除 API 配置')}
        icon={Trash2}
        close={() => !saving && toggleConfirm(false)}
      >
        <div className="modal-body">
          <p>
            {tr('将移除本机保存的服务地址、模型和密钥。')}
            {initial.hasEnv ? tr('移除后可重新使用环境变量中的配置。') : tr('本机 GPU 助手不受影响。')}
          </p>
          {result}
        </div>
        <Actions close={() => !saving && toggleConfirm(false)}>
          <Button
            variant="danger"
            className="arc-ui studio-control button destructive"
            type="button"
            disabled={saving}
            loading={saving}
            onClick={() => run('reset')}
          >
            {tr('确认移除')}
          </Button>
        </Actions>
      </Modal>
    )
  return (
    <Modal
      title={tr('API 设置')}
      style="api-settings"
      icon={Settings2}
      close={() => !saving && close(initial)}
    >
      <form onSubmit={submit} ref={form} noValidate autoComplete="off">
        <div className="modal-body">
          <div className="api-summary">
            <Server size={18} />
            <strong>Chat Completions</strong>
            <span className="end">
              {initial.source === 'saved'
                ? tr('本机配置')
                : initial.source === 'env'
                  ? tr('环境变量')
                  : tr('未配置')}
            </span>
          </div>
          <div className="field">
            <label htmlFor="api-base">{tr('服务地址')}</label>
            <Input
              id="api-base"
              type="url"
              inputMode="url"
              autoCapitalize="none"
              spellCheck={false}
              name="baseUrl"
              data-focus
              required
              maxLength={2048}
              disabled={!!busy}
              value={baseUrl}
              aria-invalid={invalid('baseUrl')}
              aria-describedby={invalid('baseUrl') ? 'api-result' : 'api-base-hint'}
              placeholder="https://api.example.com/v1"
              onChange={(e) => {
                if (key && address && address !== endpoint(e.target.value)) {
                  setKey('')
                  setKeyCleared(true)
                  reveal(false)
                }
                setBase(e.target.value)
                editService()
              }}
            />
            <small id="api-base-hint">
              {tr('填写 API 基址或完整的 /chat/completions 地址。本机可用 HTTP。')}
            </small>
          </div>
          <div className="field">
            <div className="row">
              <label htmlFor="api-secret">{tr('API 密钥')}</label>
              <span className="subtle">{tr('可选')}</span>
              {initial.hasKey && sameEndpoint && !key && (
                <button
                  type="button"
                  className="plain end"
                  disabled={!!busy}
                  onClick={() => {
                    remove(!removeKey)
                    editService()
                  }}
                >
                  {removeKey ? tr('保留原密钥') : tr('移除密钥')}
                </button>
              )}
            </div>
            <div className="arc-ui studio-control api-secret">
              <PasswordField
                label={tr('API 密钥')}
                externalLabel
                revealed={visible}
                onRevealedChange={reveal}
                disableReveal={!key}
                messages={{ showPassword: tr('显示密钥'), hidePassword: tr('隐藏密钥') }}
                id="api-secret"
                name="key"
                autoComplete="off"
                spellCheck={false}
                autoCapitalize="none"
                disabled={!!busy}
                value={key}
                maxLength={4096}
                aria-invalid={invalid('key')}
                aria-describedby={invalid('key') ? 'api-result' : 'api-key-hint'}
                placeholder={retain ? tr('已配置，留空沿用原密钥') : tr('无需认证时可留空')}
                onChange={(e) => {
                  setKey(e.target.value)
                  setKeyCleared(false)
                  if (!e.target.value) reveal(false)
                  editService()
                }}
              />
            </div>
            <small id="api-key-hint" aria-live="polite">
              {keyCleared && !retain
                ? tr('地址已更改，已清空刚输入的密钥。')
                : initial.hasKey && !sameEndpoint
                  ? tr('地址已更改，不会沿用原密钥。')
                  : removeKey && !key
                    ? tr('保存后将使用无密钥连接。')
                    : tr('只填写密钥内容，无需 Bearer 前缀。')}
            </small>
          </div>
          <div className="field">
            {models.length ? (
              <span>{tr('模型 ID')}</span>
            ) : (
              <label htmlFor="api-model">{tr('模型 ID')}</label>
            )}
            <div className="row api-model">
              {models.length ? (
                <SelectField
                  label={tr('模型 ID')}
                  className="label-hidden"
                  id="api-model"
                  name="model"
                  value={model}
                  required
                  disabled={!!busy}
                  placeholder={tr('请选择模型')}
                  aria-invalid={invalid('model')}
                  aria-describedby={invalid('model') ? 'api-result' : undefined}
                  options={Array.from(new Set([model, ...models].filter(Boolean))).map((id) => ({
                    value: id,
                    label: id,
                  }))}
                  onValueChange={(value) => {
                    setModel(value)
                    setFeedback(undefined)
                  }}
                />
              ) : (
                <Input
                  id="api-model"
                  name="model"
                  spellCheck={false}
                  autoCapitalize="none"
                  placeholder={tr('填写服务商提供的模型 ID')}
                  required
                  value={model}
                  disabled={!!busy}
                  maxLength={256}
                  aria-invalid={invalid('model')}
                  aria-describedby={invalid('model') ? 'api-result' : undefined}
                  onChange={(e) => {
                    setModel(e.target.value)
                    setFeedback(undefined)
                  }}
                />
              )}
              <button
                type="button"
                className="button compact"
                disabled={!!busy}
                onClick={() => (models.length ? editService() : run('models'))}
              >
                {busy === 'models' ? (
                  <LoaderCircle size={15} className="spin" />
                ) : models.length ? (
                  <Pencil size={14} />
                ) : (
                  <List size={16} />
                )}
                {models.length ? tr('手动输入') : tr('获取模型')}
              </button>
            </div>
          </div>
          <div className="api-note">
            <LockKeyhole size={15} />
            <p>
              {tr(
                '手动填写的密钥保存在本机。Windows 使用当前用户加密，Linux 使用仅本人可读写的明文文件。测试只发送固定短消息，可能消耗少量额度。',
              )}
            </p>
          </div>
        </div>
        {result}
        <div className="actions">
          {initial.source === 'saved' && (
            <button
              type="button"
              className="plain danger-text"
              disabled={!!busy}
              onClick={() => toggleConfirm(true)}
            >
              <Trash2 size={15} />
              {tr('移除配置')}
            </button>
          )}
          <Button
            variant="secondary"
            type="button"
            className="arc-ui studio-control button"
            disabled={!!busy}
            loading={busy === 'test'}
            onClick={() => run('test')}
          >
            <PlugZap size={16} />
            {tr('测试连接')}
          </Button>
          <Button
            variant="primary"
            className="arc-ui studio-control button primary"
            disabled={!!busy}
            loading={saving}
            type="submit"
          >
            {tr('保存并使用')}
          </Button>
        </div>
      </form>
    </Modal>
  )
}
