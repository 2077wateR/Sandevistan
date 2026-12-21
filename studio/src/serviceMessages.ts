import { signalServiceMessages } from './signalMessages.ts'
import { databaseServiceMessages } from './databaseMessages.ts'
import { streamMessages } from './streamMessages.ts'
import { miningServiceMessages } from './miningMessages.ts'
// Simplified Chinese source text → [English, Korean, Japanese]. Keep placeholders in every translation.
export const serviceMessages = {
  ...signalServiceMessages,
  ...databaseServiceMessages,
  ...streamMessages,
  ...miningServiceMessages,
  // Market
  美国: ['United States', '미국', '米国'],
  '中国 A 股': ['China A-shares', '중국 A주', '中国 A 株'],
  日本: ['Japan', '일본', '日本'],
  韩国: ['South Korea', '한국', '韓国'],
  'A 股全市场': ['China A-shares', '중국 A주 전체', '中国 A 株全銘柄'],
  美股日线: ['US daily prices', '미국 주식 일봉', '米国株の日足'],
  模拟市场: ['Simulated market', '모의 시장', '模擬市場'],
  本地行情: ['Local prices', '로컬 시세', 'ローカル相場'],
  '亚洲市场 ETF': ['Asia ETFs', '아시아 ETF', 'アジア ETF'],
  'Twelve Data 全集': ['Twelve Data · All', 'Twelve Data 전체', 'Twelve Data 全銘柄'],
  美股七姐妹: ['Magnificent Seven', '미국 빅테크 7종목', '米国主要 7 銘柄'],
  '美股指数 ETF': ['US index ETFs', '미국 지수 ETF', '米国指数 ETF'],
  热门美股: ['Popular US stocks', '미국 인기 주식', '米国人気株'],
  'A 股 ETF': ['China A-share ETFs', '중국 A주 ETF', '中国 A 株 ETF'],

  // Templates
  量价反转策略: ['Price-volume reversal', '가격·거래량 반전', '価格・出来高リバーサル'],
  '结合短期反转与相对成交量，降低放量标的的权重。': [
    'Combine short-term reversal with relative volume to reduce exposure to unusually high volume.',
    '단기 반전과 상대 거래량을 결합해 거래량이 급증한 종목의 비중을 낮춥니다.',
    '短期リバーサルと相対出来高を組み合わせ、出来高が急増した銘柄の比率を下げます。',
  ],
  '# 计算短期反转因子': ['# Short-term reversal', '# 단기 반전 팩터 계산', '# 短期リバーサルを計算'],
  '# 计算相对成交量': ['# Relative volume', '# 상대 거래량 계산', '# 相対出来高を計算'],
  '# 合成量价信号': [
    '# Combine price and volume',
    '# 가격과 거래량 신호 결합',
    '# 価格と出来高のシグナルを合成',
  ],
  双均线动量: ['Moving average momentum', '이동평균 모멘텀', '移動平均モメンタム'],
  '比较短期与长期均线，捕捉价格趋势。': [
    'Compare short and long moving averages to capture the price trend.',
    '단기와 장기 이동평균을 비교해 가격 추세를 포착합니다.',
    '短期と長期の移動平均を比較し、価格のトレンドを捉えます。',
  ],
  '# 快慢均线': ['# Fast and slow averages', '# 단기 및 장기 이동평균', '# 短期と長期の移動平均'],
  '# 横截面动量': ['# Cross-sectional momentum', '# 횡단면 모멘텀', '# クロスセクションのモメンタム'],
  低波动策略: ['Low volatility', '저변동성 전략', '低ボラティリティ戦略'],
  '按收益率波动从低到高选择标的。': [
    'Select instruments in order of increasing return volatility.',
    '수익률 변동성이 낮은 종목부터 선택합니다.',
    'リターンの変動が小さい銘柄から順に選択します。',
  ],
  '# 日收益标准差': [
    '# Daily return standard deviation',
    '# 일별 수익률 표준편차',
    '# 日次リターンの標準偏差',
  ],
  '# 低波动优先': ['# Favor lower volatility', '# 낮은 변동성 우선', '# 低ボラティリティを優先'],
  'MACD 趋势': ['MACD trend', 'MACD 추세', 'MACD トレンド'],
  '用快慢指数均线与信号线构造相对动量。': [
    'Measure relative momentum with fast and slow exponential averages and a signal line.',
    '단기 및 장기 지수이동평균과 신호선으로 상대 모멘텀을 계산합니다.',
    '短期・長期の指数移動平均とシグナル線から相対モメンタムを算出します。',
  ],
  '# MACD 柱值': ['# MACD histogram', '# MACD 히스토그램', '# MACD ヒストグラム'],
  '# 按价格归一化': ['# Normalize by price', '# 가격으로 정규화', '# 価格で正規化'],
  'RSI 反转': ['RSI reversal', 'RSI 반전', 'RSI リバーサル'],
  '用 RSI 衡量近期相对强弱，优先选择弱势标的。': [
    'Use RSI to measure recent relative strength and favor weaker instruments.',
    'RSI로 최근 상대 강도를 측정해 약세 종목에 우선순위를 부여합니다.',
    'RSI で直近の相対的な強さを測り、弱い銘柄を優先します。',
  ],
  '# 计算相对强弱': ['# Compute relative strength', '# 상대 강도 계산', '# 相対強度を計算'],
  '# 反转打分': ['# Score reversal', '# 반전 점수 계산', '# リバーサルをスコア化'],
  价格动量: ['Price momentum', '가격 모멘텀', '価格モメンタム'],
  '使用滞后的区间收益衡量动量。': [
    'Measure momentum with lagged period returns.',
    '시차를 둔 구간 수익률로 모멘텀을 측정합니다.',
    '遅延させた期間リターンでモメンタムを測定します。',
  ],
  '# 跳过最近若干期': ['# Skip recent periods', '# 최근 기간 제외', '# 直近の期間を除外'],
  '# 对动量排名': ['# Rank momentum', '# 모멘텀 순위 계산', '# モメンタムを順位付け'],

  // Operators
  '截面百分位排名，按列顺序处理相同值': [
    'Cross-sectional percentile rank, breaking ties in column order',
    '횡단면 백분위 순위. 동점은 열 순서로 처리',
    '横断面のパーセンタイル順位。同値は列順で処理',
  ],
  截面标准化: ['Cross-sectional standardization', '횡단면 표준화', '横断面で標準化'],
  减去截面均值: ['Subtract the cross-sectional mean', '횡단면 평균 빼기', '横断面の平均を減算'],
  '向后滞后 p 期': ['Lag by p periods', 'p기간 지연', 'p 期遅らせる'],
  '与 p 期前的差值': ['Difference from p periods ago', 'p기간 전과의 차이', 'p 期前との差'],
  '过去 p 期的涨跌幅': ['Percentage change over p periods', '최근 p기간 등락률', '過去 p 期の変化率'],
  '过去 p 期的均值': ['Mean over the last p periods', '최근 p기간 평균', '過去 p 期の平均'],
  '过去 p 期的总和': ['Sum over the last p periods', '최근 p기간 합계', '過去 p 期の合計'],
  '过去 p 期的样本标准差': [
    'Sample standard deviation over p periods',
    '최근 p기간 표본 표준편차',
    '過去 p 期の標本標準偏差',
  ],
  '过去 p 期最大值': ['Maximum over the last p periods', '최근 p기간 최댓값', '過去 p 期の最大値'],
  '过去 p 期最小值': ['Minimum over the last p periods', '최근 p기간 최솟값', '過去 p 期の最小値'],
  两个序列在窗口内的相关系数: [
    'Rolling correlation between two series',
    '두 시계열의 이동 상관계수',
    '窓内の 2 系列の相関係数',
  ],
  指数移动平均: ['Exponential moving average', '지수이동평균', '指数移動平均'],
  'MACD 柱值，依次为价格、快线、慢线和信号周期': [
    'MACD histogram using price, fast, slow and signal periods',
    'MACD 히스토그램. 가격, 단기, 장기, 신호 기간 순',
    'MACD ヒストグラム。価格、短期、長期、シグナル期間の順',
  ],
  相对强弱指标: ['Relative strength index', '상대강도지수', '相対力指数'],
  按条件选择第二或第三个值: [
    'Choose the second or third argument by condition',
    '조건에 따라 두 번째 또는 세 번째 값 선택',
    '条件に応じて第 2 または第 3 引数を選択',
  ],
  绝对值: ['Absolute value', '절댓값', '絶対値'],
  符号: ['Sign', '부호', '符号'],
  自然对数: ['Natural logarithm', '자연로그', '自然対数'],
  平方根: ['Square root', '제곱근', '平方根'],
  逐元素取较小值: ['Element-wise minimum', '원소별 최솟값', '要素ごとの最小値'],
  逐元素取较大值: ['Element-wise maximum', '원소별 최댓값', '要素ごとの最大値'],

  // formula
  '最多支持 8 个参数轴': [
    'Up to 8 parameter axes are supported.',
    '파라미터 축은 최대 8개입니다.',
    'パラメーター軸は最大 8 本です。',
  ],
  参数轴格式无效: [
    'Invalid parameter axis format.',
    '파라미터 축 형식이 잘못되었습니다.',
    'パラメーター軸の形式が無効です。',
  ],
  '参数名应以英文字母开头，只含字母、数字或下划线，最长 32 位': [
    'Start with a Latin letter. Use up to 32 letters, digits or underscores.',
    '영문자로 시작하고 영문자, 숫자, 밑줄만 사용해 32자 이내로 입력하세요.',
    '英字で始め、英数字とアンダースコアで 32 文字以内にしてください。',
  ],
  '参数名 {0} 重复或与已有字段冲突': [
    'Parameter {0} is duplicated or conflicts with an existing field.',
    '파라미터 {0}이 중복되거나 기존 필드와 충돌합니다.',
    'パラメーター {0} が重複しているか、既存のフィールドと競合しています。',
  ],
  '{0} 需要有限数值，绝对值不超过 10¹²': [
    '{0} requires finite values between −10¹² and 10¹².',
    '{0}의 값은 −10¹²에서 10¹² 사이의 유한한 수여야 합니다.',
    '{0} には絶対値が 10¹² 以下の有限値が必要です。',
  ],
  '{0} 包含重复值': [
    '{0} contains duplicate values.',
    '{0}에 중복된 값이 있습니다.',
    '{0} に重複した値があります。',
  ],
  '单次最多支持 {0} 组，请缩小参数范围': [
    'Limit of {0} sets per run. Reduce the parameter range.',
    '한 번에 최대 {0}개 조합을 지원합니다. 파라미터 범위를 줄이세요.',
    '1 回の上限は {0} 組です。パラメーターの範囲を狭めてください。',
  ],
  '策略需要 1 至 4096 个字符': [
    'Strategy code must contain 1 to 4,096 characters.',
    '전략 코드는 1~4,096자로 입력하세요.',
    '戦略コードは 1 〜 4,096 文字で入力してください。',
  ],
  '第 {0} 行语法错误，请检查括号和运算符': [
    'Syntax error on line {0}. Check parentheses and operators.',
    '{0}행 구문 오류입니다. 괄호와 연산자를 확인하세요.',
    '{0} 行目の構文エラーです。括弧と演算子を確認してください。',
  ],
  '请写入有效因子，最多 32 条语句、384 个语法节点': [
    'Enter a valid factor with up to 32 statements and 384 syntax nodes.',
    '유효한 팩터를 입력하세요. 문장은 최대 32개, 구문 노드는 최대 384개입니다.',
    '有効なファクターを入力してください。上限は 32 文、構文ノード 384 個です。',
  ],
  '变量名 {0} 无效或已被占用': [
    'Variable name {0} is invalid or already in use.',
    '변수 이름 {0}이 잘못되었거나 이미 사용 중입니다.',
    '変数名 {0} が無効か、既に使用されています。',
  ],
  '请用 score = ... 输出因子，或以单个表达式结尾': [
    'Assign the output to score or end with a single expression.',
    '결과를 score에 할당하거나 단일 표현식으로 마무리하세요.',
    '出力を score に代入するか、最後に単一の式を記述してください。',
  ],
  仅支持变量赋值及最终的因子表达式: [
    'Only variable assignments and a final factor expression are supported.',
    '변수 할당과 마지막 팩터 표현식만 지원합니다.',
    '変数への代入と最終ファクター式のみ使用できます。',
  ],
  '赋值或输出必须包含行情序列，参数请在网格中设置': [
    'Assignments and output must include a market series. Set parameters in the grid.',
    '할당 또는 출력에는 시세 시계열이 필요합니다. 파라미터는 그리드에서 설정하세요.',
    '代入または出力に相場の時系列を含めてください。パラメーターはグリッドで設定します。',
  ],
  '参数 {0} 未用于输出，请在公式中使用或移除该参数': [
    'Unused parameter {0}. Use it in the output or remove it.',
    '파라미터 {0}이 출력에 사용되지 않았습니다. 수식에 사용하거나 삭제하세요.',
    'パラメーター {0} が出力に使われていません。式に使用するか削除してください。',
  ],
  '第 {0} 行 · {1}': ['Line {0} · {1}', '{0}행 · {1}', '{0} 行目 · {1}'],
  'portfolio 必须是最后一条语句且只能定义一次': [
    'Define portfolio once, on the final line.',
    'portfolio는 마지막 줄에 한 번만 정의하세요.',
    'portfolio は最後の行に一度だけ定義してください。',
  ],
  'portfolio 不能用作网格参数名': [
    'Choose a different grid parameter name. portfolio is reserved.',
    'portfolio는 예약어입니다. 다른 그리드 매개변수 이름을 선택하세요.',
    'portfolio は予約済みです。別のグリッドパラメーター名を入力してください。',
  ],
  '请在 portfolio 中传入因子或在前面定义 score': [
    'Pass a factor to portfolio or define score above it.',
    'portfolio에 팩터를 전달하거나 위에 score를 정의하세요.',
    'portfolio にファクターを渡すか、その上で score を定義してください。',
  ],
  'portfolio 请使用 long_top_k(...) 或 long_short(...)': [
    'Use long_top_k(...) or long_short(...) for portfolio.',
    'portfolio에는 long_top_k(...) 또는 long_short(...)를 사용하세요.',
    'portfolio に long_top_k(...) または long_short(...) を使用してください。',
  ],
  'portfolio 参数需使用对应的关键字和固定数值': [
    'Use the supported portfolio keyword arguments with numeric literals.',
    'portfolio에 지원되는 키워드 인수와 고정 숫자를 사용하세요.',
    'portfolio に対応するキーワード引数と固定の数値を使用してください。',
  ],
  '{0} 需要参数 {1}': ['{0} requires {1}.', '{0}에 {1} 인수가 필요합니다.', '{0} に {1} 引数が必要です。'],
  'rebalance_every 应为 1 至 252 之间的整数': [
    'Enter an integer from 1 to 252 for rebalance_every.',
    'rebalance_every에는 1부터 252까지의 정수를 입력하세요.',
    'rebalance_every に 1～252 の整数を入力してください。',
  ],
  'k 应为 1 至 10000 之间的整数': [
    'Enter an integer from 1 to 10000 for k.',
    'k에는 1부터 10000까지의 정수를 입력하세요.',
    'k に 1～10000 の整数を入力してください。',
  ],
  'long_pct 和 short_pct 应为 0.0001 至 0.9999 的小数，最多四位小数': [
    'Enter fractions from 0.0001 to 0.9999 with up to four decimal places for long_pct and short_pct.',
    'long_pct와 short_pct는 0.0001부터 0.9999까지 소수점 이하 최대 네 자리로 입력하세요.',
    'long_pct と short_pct は 0.0001～0.9999 の小数で、小数点以下 4 桁以内にしてください。',
  ],
  '未定义 {0} 周期，请在参数网格中添加同名参数或填写正整数': [
    'Undefined period {0}. Add it to the grid or enter a positive integer.',
    '기간에 사용할 {0} 파라미터가 없습니다. 그리드에 추가하거나 양의 정수를 입력하세요.',
    '期間 {0} が未定義です。グリッドに追加するか正の整数を入力してください。',
  ],
  周期需要填写正整数或网格参数名: [
    'Use a positive integer or a grid parameter for the period.',
    '기간에는 양의 정수나 그리드 파라미터 이름을 사용하세요.',
    '期間には正の整数またはグリッドのパラメーター名を指定してください。',
  ],
  '周期必须是 1 到 504 之间的整数': [
    'Period must be an integer from 1 to 504.',
    '기간은 1~504 사이의 정수여야 합니다.',
    '期間は 1 〜 504 の整数で指定してください。',
  ],
  '未定义 {0}，请先赋值或在参数网格中添加': [
    'Undefined name {0}. Assign it first or add it to the grid.',
    '{0} 변수에 값이 없습니다. 먼저 값을 할당하거나 그리드에 추가하세요.',
    '{0} は未定義です。先に値を代入するかグリッドに追加してください。',
  ],
  '{0} 需要 {1} 个位置参数': [
    '{0} expects {1} positional argument{1:s}.',
    '{0}에 위치 인수 {1}개가 필요합니다.',
    '{0} には位置引数が {1} 個必要です。',
  ],
  'MACD 每个组合都应满足快线周期 ≤ 慢线周期': [
    'Every MACD set requires a fast period no longer than the slow period.',
    '모든 MACD 조합에서 단기 주기는 장기 주기 이하여야 합니다.',
    'すべての MACD で短期の期間を長期以下にしてください。',
  ],
  '{0} 的周期至少为 2': [
    'The period for {0} must be at least 2.',
    '{0}의 기간은 2 이상이어야 합니다.',
    '{0} の期間は 2 以上にしてください。',
  ],
  '仅支持行情字段、数字、网格参数、算术、比较和算子库中的函数': [
    'Only market fields, numbers, grid parameters, arithmetic, comparisons and listed operators are supported.',
    '시세 필드, 숫자, 그리드 파라미터, 산술, 비교 및 등록된 연산자만 지원합니다.',
    '相場フィールド、数値、グリッドのパラメーター、算術、比較、演算子一覧の関数のみ使用できます。',
  ],
  '{0} 需要行情序列作为输入': [
    '{0} requires a market series as input.',
    '{0}에 시세 시계열 입력이 필요합니다.',
    '{0} の入力には相場の時系列が必要です。',
  ],
  '表达式过于复杂，请简化嵌套': [
    'Expression too complex. Reduce nesting.',
    '표현식이 너무 복잡합니다. 중첩을 줄이세요.',
    '式が複雑すぎます。入れ子を減らしてください。',
  ],

  // engine
  '请提供有效的时段列表，含主时段最多 {0} 段': [
    'Enter a valid list of up to {0} periods including the main one.',
    '기본 기간을 포함해 최대 {0}개의 유효한 기간을 입력하세요.',
    'メイン期間を含めて最大 {0} 件の有効な期間を指定してください。',
  ],
  '时段 {0} 的': ['Period {0} · ', '기간 {0} · ', '期間 {0} · '],
  '{0}起止日期格式无效': [
    '{0}Invalid date range format.',
    '{0}날짜 범위 형식이 잘못되었습니다.',
    '{0}日付範囲の形式が無効です。',
  ],
  '请选择完整的{0}起止日期': [
    '{0}Select both start and end dates.',
    '{0}시작일과 종료일을 모두 선택하세요.',
    '{0}開始日と終了日を両方選択してください。',
  ],
  '{0}日期无效，请重新选择': [
    '{0}Invalid date. Choose another date.',
    '{0}날짜가 잘못되었습니다. 다시 선택하세요.',
    '{0}日付が無効です。選び直してください。',
  ],
  '{0}开始日期应早于结束日期': [
    '{0}Start date must precede end date.',
    '{0}시작일은 종료일보다 빨라야 합니다.',
    '{0}開始日は終了日より前にしてください。',
  ],
  '时段 {0} 与时段 {1} 重复，请调整或移除': [
    'Period {0} duplicates period {1}. Adjust or remove it.',
    '기간 {0}이 기간 {1}과 중복됩니다. 조정하거나 삭제하세요.',
    '期間 {0} が期間 {1} と重複します。調整または削除してください。',
  ],
  '策略名称应为 1 到 60 个字符': [
    'Strategy name must contain 1 to 60 characters.',
    '전략 이름은 1~60자로 입력하세요.',
    '戦略名は 1 〜 60 文字で入力してください。',
  ],
  请先选择有效的数据集: [
    'Choose a valid dataset first.',
    '먼저 유효한 데이터 세트를 선택하세요.',
    '有効なデータセットを先に選択してください。',
  ],
  '仅支持 Top K 多头或按比例多空': [
    'Choose long top K or long/short by rank.',
    '상위 K개 매수 또는 순위 비율 롱숏을 선택하세요.',
    '上位 K 銘柄ロングまたは順位比率でロング・ショートを選択してください。',
  ],
  '做多和做空比例均须在 0.01% 至 99.99% 之间，最多两位小数': [
    'Enter 0.01% to 99.99% for each side with up to two decimal places.',
    '각 비율은 0.01%~99.99% 범위에서 소수점 둘째 자리까지 입력하세요.',
    '各比率は 0.01% から 99.99% まで、小数点以下 2 桁以内で入力してください。',
  ],
  '做多和做空比例之和不能超过 100%': [
    'Long and short shares cannot exceed 100% in total.',
    '매수와 매도 비율의 합계는 100%를 초과할 수 없습니다.',
    'ロングとショートの比率の合計は 100% 以下にしてください。',
  ],
  '计算节点未确认多空比例，请更新 Studio 后重试': [
    'The worker did not confirm the long/short percentages. Update Studio and retry.',
    '계산 노드가 롱숏 비율을 확인하지 않았습니다. Studio를 업데이트한 후 다시 시도하세요.',
    '計算ノードがロングとショートの比率を確認できませんでした。Studio を更新して再試行してください。',
  ],
  持仓数: ['Holdings', '보유 종목 수', '保有銘柄数'],
  调仓周期: ['Rebalance interval', '리밸런싱 주기', 'リバランス間隔'],
  信号滞后: ['Signal lag', '신호 시차', 'シグナルの遅延'],
  '{0}应为 {1} 至 {2} 之间的整数': [
    '{0} must be an integer between {1} and {2}.',
    '{0} 항목은 {1}~{2} 사이의 정수여야 합니다.',
    '{0} は {1} 〜 {2} の整数で指定してください。',
  ],
  '单边费率应为 0 到 500 个基点': [
    'Fee per side must be between 0 and 500 bp.',
    '편도 수수료는 0~500 bp여야 합니다.',
    '片道手数料は 0 〜 500 bp で指定してください。',
  ],
  '请选择不超过 2 MiB 的曲线 CSV 文件': [
    'Choose a curve CSV file up to 2 MiB',
    '2 MiB 이하의 곡선 CSV 파일을 선택하세요',
    '2 MiB 以下のカーブ CSV ファイルを選択してください',
  ],
  '曲线 CSV 格式无效，请检查表头、日期顺序和利率数值': [
    'Invalid curve CSV. Check the header, date order, and rate values.',
    '곡선 CSV 형식이 잘못되었습니다. 헤더, 날짜 순서, 금리 값을 확인하세요.',
    'カーブ CSV の形式が無効です。ヘッダー、日付の順序、金利の値を確認してください。',
  ],
  年化无风险利率来源无效: [
    'Invalid annual risk-free rate source',
    '연간 무위험 수익률 출처가 잘못되었습니다',
    '年率無リスク金利の参照元が無効です',
  ],
  '本机缺少所选无风险利率曲线，请重新导入 CSV 或选择其他曲线': [
    'The chosen curve is missing locally. Import its CSV again or choose another curve.',
    '선택한 곡선이 로컬에 없습니다. CSV를 다시 가져오거나 다른 곡선을 선택하세요.',
    '選択したカーブがこの端末にありません。CSV を再度インポートするか、別のカーブを選択してください。',
  ],
  对照基准设置无效: [
    'Invalid benchmark setting.',
    '벤치마크 설정이 올바르지 않습니다.',
    'ベンチマークの設定が無効です。',
  ],
  '返回的基准与配置不匹配，请确认工作台版本一致': [
    'The returned benchmark does not match the configuration. Check that the Studio versions match.',
    '반환된 벤치마크가 설정과 일치하지 않습니다. Studio 버전이 같은지 확인하세요.',
    '返されたベンチマークが設定と一致しません。Studio のバージョンが同じか確認してください。',
  ],
  '数据缺少字段 {0}': [
    'Missing data fields: {0}',
    '누락된 데이터 필드: {0}',
    '不足しているデータフィールド： {0}',
  ],
  '没有收到 CUDA 组合结果': [
    'No CUDA results received.',
    'CUDA 결과를 받지 못했습니다.',
    'CUDA の計算結果を受信できませんでした。',
  ],
  显卡任务分配无效: [
    'Invalid GPU task allocation.',
    'GPU 작업 배분이 잘못되었습니다.',
    'GPU のタスク割り当てが無効です。',
  ],
  导入的数据只允许在本机运行: [
    'Imported data can only run locally.',
    '가져온 데이터는 로컬에서만 실행할 수 있습니다.',
    '読み込んだデータはローカルでのみ使用できます。',
  ],
  '所选 CUDA 显卡不可用，请到计算资源页重新检测': [
    'Selected CUDA GPU unavailable. Refresh the Compute page.',
    '선택한 CUDA GPU를 사용할 수 없습니다. 컴퓨팅 자원에서 다시 감지하세요.',
    '選択した CUDA GPU は利用できません。計算リソースで再検出してください。',
  ],
  当前系统不支持所选显卡的计算能力: [
    'This system does not support the selected GPU’s compute capability.',
    '이 시스템은 선택한 GPU의 연산 능력 버전을 지원하지 않습니다.',
    'このシステムは選択した GPU のコンピュート能力に対応していません。',
  ],
  正在对齐行情: ['Aligning market data', '시세 데이터 정렬 중', '相場データを整列中'],
  '时段 {0}/{1} · {2}': ['Period {0}/{1} · {2}', '기간 {0}/{1} · {2}', '期間 {0}/{1} · {2}'],
  '轻量运行包最多支持 8192 个标的，请改用已有项目': [
    'Lightweight runtime limit of 8,192 instruments. Use an existing project.',
    '경량 실행 패키지는 최대 8,192개 종목을 지원합니다. 기존 프로젝트를 사용하세요.',
    '軽量実行パッケージは最大 8,192 銘柄に対応します。既存のプロジェクトを使用してください。',
  ],
  正在校验或创建远端运行包: [
    'Checking or creating remote runtime',
    '원격 실행 패키지 확인 또는 생성 중',
    'リモート実行パッケージを確認または作成中',
  ],
  已复用远端运行包: ['Reused remote runtime', '원격 실행 패키지 재사용', 'リモート実行パッケージを再利用'],
  已创建远端运行包: ['Created remote runtime', '원격 실행 패키지 생성 완료', 'リモート実行パッケージを作成'],
  正在编译并执行因子: [
    'Compiling and evaluating factor',
    '팩터 컴파일 및 계산 중',
    'ファクターをコンパイル・計算中',
  ],
  '预热数据不足，请缩短窗口': [
    'Insufficient warm-up data. Shorten the window.',
    '준비 데이터가 부족합니다. 윈도우를 줄이세요.',
    '準備データが不足しています。窓幅を短くしてください。',
  ],
  正在汇总远端组合表现: ['Aggregating remote results', '원격 조합 결과 집계 중', 'リモートの結果を集計中'],
  正在汇总组合表现: ['Aggregating results', '조합 결과 집계 중', '結果を集計中'],

  // market
  '时段 {0}（{1} 至 {2}）': [
    'Period {0} ({1} to {2}) · ',
    '기간 {0}({1} ~ {2}) · ',
    '期間 {0}（{1} ～ {2}）· ',
  ],
  '{0}日期超出数据范围 {1} 至 {2}': [
    '{0}Dates are outside the data range of {1} to {2}.',
    '{0}날짜가 데이터 범위({1} ~ {2})를 벗어났습니다.',
    '{0}日付がデータの範囲（{1} ～ {2}）を超えています。',
  ],
  '{0}预热及结算后不足两个交易日，请延长区间或缩短窗口': [
    '{0}Fewer than two trading days remain after warm-up and settlement. Extend the date range or shorten the window.',
    '{0}준비 기간과 결제일을 제외한 거래일이 2일 미만입니다. 기간을 늘리거나 윈도 크기를 줄이세요.',
    '{0}準備期間と決済を考慮すると取引日が2日未満です。対象期間を延ばすか、計算窓を短くしてください。',
  ],
  '组合数与所有时段结算日总数的乘积不能超过 16 万，请减少组合或缩短时段': [
    'Parameter sets × settlement days across all periods must not exceed 160,000. Reduce the sets or shorten the periods.',
    '조합 수와 전체 기간의 총 결제일 수를 곱한 값은 160,000 이하여야 합니다. 조합 수나 기간을 줄이세요.',
    '組み合わせ数と全期間の決済日数の積は16万以下にしてください。組み合わせを減らすか、期間を短くしてください。',
  ],
  '行情至少要有三个不同的有效交易日，日期必须严格递增': [
    'Use at least three distinct trading dates in ascending order.',
    '서로 다른 유효 거래일이 3일 이상이어야 하며 날짜는 오름차순이어야 합니다.',
    '有効な取引日を重複なしで3日以上、日付の昇順で指定してください。',
  ],
  请至少提供两个标的: [
    'Provide at least two instruments.',
    '종목을 2개 이상 입력하세요.',
    '銘柄を2つ以上指定してください。',
  ],
  日线缓存维度不匹配: [
    'Daily price cache dimensions do not match.',
    '일봉 캐시의 차원이 일치하지 않습니다.',
    '日足キャッシュの次元が一致しません。',
  ],
  '模拟行情需要 CUDA 显卡': [
    'Simulated data requires a CUDA GPU.',
    '모의 시세에는 CUDA GPU가 필요합니다.',
    '模擬相場には CUDA 対応 GPU が必要です。',
  ],
  'CSV 表头至少需要 date,code,close，且字段不能重名': [
    'The CSV header must include date, code and close, with no duplicate fields.',
    'CSV 헤더에 date, code, close가 필요하며 필드 이름은 중복될 수 없습니다.',
    'CSV のヘッダーには date、code、close が必要です。列名は重複できません。',
  ],
  'CSV 第 {0} 行字段、数值无效或日期与代码重复': [
    'CSV row {0} has invalid fields or values, or a duplicate date and code pair.',
    'CSV {0}행에 잘못된 필드나 값이 있거나 날짜와 코드 조합이 중복됩니다.',
    'CSV の{0}行目に無効な列や値があるか、日付とコードの組み合わせが重複しています。',
  ],
  '数据集名称应为 1 到 48 个字符': [
    'Dataset name must contain 1 to 48 characters.',
    '데이터 세트 이름은 1~48자로 입력하세요.',
    'データセット名は1～48文字で入力してください。',
  ],
  '请使用 UTF-8 编码的 CSV 文件': [
    'Use a UTF-8 encoded CSV file.',
    'UTF-8로 인코딩된 CSV 파일을 사용하세요.',
    'UTF-8 でエンコードされた CSV ファイルを使用してください。',
  ],
  'CSV 最多支持 20 万行': [
    'CSV files can contain up to 200,000 rows.',
    'CSV 파일은 최대 200,000행까지 지원합니다.',
    'CSV は最大20万行までです。',
  ],
  '对齐后的数据过大，请缩小时间或标的范围': [
    'The aligned data is too large. Reduce the date range or number of instruments.',
    '정렬된 데이터가 너무 큽니다. 기간이나 종목 수를 줄이세요.',
    'データの整列後のサイズが大きすぎます。期間または銘柄数を減らしてください。',
  ],
  标的清单与行情代码不匹配: [
    'The instrument list does not match the market data codes.',
    '종목 목록과 시세 데이터의 코드가 일치하지 않습니다.',
    '銘柄一覧と相場データのコードが一致しません。',
  ],
  数据集编号无效: ['Invalid dataset ID.', '데이터 세트 ID가 잘못되었습니다.', 'データセット ID が無効です。'],
  '所选数据已不存在或文件不完整，请刷新后重新选择。': [
    'Some selected files are missing or incomplete. Refresh and select again.',
    '선택한 파일이 없거나 불완전합니다. 새로고침 후 다시 선택하세요.',
    '選択したファイルが存在しないか、不完全です。画面を更新して選び直してください。',
  ],
  '任务正在使用这份行情，请在任务结束后删除': [
    'A running job is using this dataset. Wait for it to finish before deleting the dataset.',
    '실행 중인 작업에서 이 데이터를 사용하고 있습니다. 작업이 끝난 후 삭제하세요.',
    '実行中のジョブがこのデータセットを使用しています。ジョブが終了してから削除してください。',
  ],
  '持仓数超过数据集的 {0} 个标的': [
    'Holdings exceed the {0} instrument{0:s} in this dataset.',
    '보유 종목 수가 데이터 세트의 종목 수({0}개)를 초과합니다.',
    '保有銘柄数がデータセットの銘柄数（{0}）を超えています。',
  ],
  行情字段形状不一致: [
    'Market fields have inconsistent dimensions.',
    '시세 필드의 차원이 일치하지 않습니다.',
    '相場データの各列の次元が一致しません。',
  ],

  // jobs
  回测编号无效: ['Invalid backtest ID.', '백테스트 ID가 잘못되었습니다.', 'バックテスト ID が無効です。'],
  '返回的时段或配置与请求不匹配，请确认工作台版本一致': [
    'The returned periods or settings differ from the request. Check that Studio versions match.',
    '반환된 기간 또는 설정이 요청과 다릅니다. Studio 버전이 일치하는지 확인하세요.',
    '返された期間または設定がリクエストと異なります。Studio のバージョンが一致するか確認してください。',
  ],
  返回的时段与请求不匹配: [
    'The returned periods differ from the request.',
    '반환된 기간이 요청과 다릅니다.',
    '返された期間がリクエストと異なります。',
  ],
  返回的参数组合与请求不匹配: [
    'The returned parameter sets differ from the request.',
    '반환된 파라미터 조합이 요청과 다릅니다.',
    '返されたパラメーターの組み合わせがリクエストと異なります。',
  ],
  '时段 {0} 的日期或逐日结果不完整': [
    'Dates or daily results are incomplete for period {0}.',
    '기간 {0}의 날짜 또는 일별 결과가 누락되었습니다.',
    '期間 {0} の日付または日次結果が不足しています。',
  ],
  请确认要在远端缓存的行情数据集和计算内核: [
    'Confirm the dataset and compute kernels to cache remotely.',
    '원격으로 캐시할 시세 데이터 세트와 연산 커널을 확인하세요.',
    'リモートにキャッシュする相場データセットと計算カーネルを確認してください。',
  ],
  '请选择有效 GPU': ['Choose a valid GPU.', '유효한 GPU를 선택하세요.', '有効な GPU を選択してください。'],
  请确认要使用的远程主机和端口: [
    'Confirm the remote host and port.',
    '원격 호스트와 포트를 확인하세요.',
    'リモートホストとポートを確認してください。',
  ],
  '本地导入的 CSV 不会发送到远程，请选择本机 GPU': [
    'Imported CSV data stays local. Choose a local GPU.',
    '가져온 CSV는 원격으로 전송되지 않습니다. 로컬 GPU를 선택하세요.',
    'インポートした CSV はリモートに送信されません。ローカル GPU を選択してください。',
  ],
  '请先手动检测并选择远程 GPU': [
    'Scan for remote GPUs manually and select one first.',
    '먼저 원격 GPU를 직접 검색하고 선택하세요.',
    '先にリモート GPU を手動で検出して選択してください。',
  ],
  请重新检测并确认远端运行包和要发送的数据集: [
    'Scan again and confirm the remote runtime and dataset to send.',
    '다시 검색한 후 원격 실행 패키지와 전송할 데이터 세트를 확인하세요.',
    '再検出し、リモート実行パッケージと送信するデータセットを確認してください。',
  ],
  '自动准备需要本机 CUDA 显卡处理行情，请改用远端已有项目': [
    'Automatic setup needs a local CUDA GPU to process market data. Use an existing remote project.',
    '자동 준비에는 시세를 처리할 로컬 CUDA GPU가 필요합니다. 기존 원격 프로젝트를 사용하세요.',
    '自動準備では相場処理にローカルの CUDA 対応 GPU が必要です。リモートの既存プロジェクトを使用してください。',
  ],
  请确认远端运行包和要发送的数据集: [
    'Confirm the remote runtime and dataset to send.',
    '원격 실행 패키지와 전송할 데이터 세트를 확인하세요.',
    'リモート実行パッケージと送信するデータセットを確認してください。',
  ],
  请先选择远程节点: [
    'Select a remote node first.',
    '먼저 원격 노드를 선택하세요.',
    '先にリモートノードを選択してください。',
  ],
  '所选本机 CUDA 显卡不可用，请重新检测': [
    'The selected local CUDA GPU is unavailable. Scan again.',
    '선택한 로컬 CUDA GPU를 사용할 수 없습니다. 다시 검색하세요.',
    '選択したローカルの CUDA 対応 GPU が利用できません。再検出してください。',
  ],
  '本机显卡列表已更改，请重新选择显卡': [
    'The list of local GPUs changed. Select your GPUs again.',
    '로컬 GPU 목록이 변경되었습니다. GPU를 다시 선택하세요.',
    'ローカル GPU の一覧が変わりました。選択し直してください。',
  ],
  请仅提交一份显卡选择: [
    'Submit a single GPU selection.',
    'GPU 선택 항목을 한 번만 제출하세요.',
    'GPU の選択は1回だけ送信してください。',
  ],
  请选择有效的显卡: ['Choose a valid GPU.', '유효한 GPU를 선택하세요.', '有効な GPU を選択してください。'],
  '显卡多于可分配的任务，请增加参数组合或时段，或减少显卡': [
    'There are more GPUs than tasks. Add parameter sets or periods, or select fewer GPUs.',
    '작업보다 GPU가 많습니다. 파라미터 조합이나 기간을 추가하거나 GPU 수를 줄이세요.',
    'タスク数より GPU が多くなっています。パラメーターの組み合わせや期間を追加するか、GPU を減らしてください。',
  ],
  '显卡重复，请勿通过多个节点选择同一张物理显卡': [
    'The same physical GPU was selected through multiple nodes. Remove the duplicate.',
    '여러 노드에서 동일한 물리 GPU를 선택했습니다. 중복 선택을 해제하세요.',
    '複数のノード経由で同じ GPU が選択されています。重複を解除してください。',
  ],
  '未找到该任务，服务可能已重启': [
    'Task not found. The service may have restarted.',
    '작업을 찾을 수 없습니다. 서비스가 다시 시작되었을 수 있습니다.',
    'タスクが見つかりません。サービスが再起動した可能性があります。',
  ],
  智能调度需要多张显卡和有效的调度方式: [
    'Smart scheduling requires multiple GPUs and a valid scheduling policy.',
    '스마트 스케줄링에는 여러 GPU와 유효한 일정 정책이 필요합니다.',
    '自動スケジューリングには複数の GPU と有効なスケジュール方式が必要です。',
  ],
  '正在启动 GPU 进程': ['Starting GPU process', 'GPU 프로세스 시작 중', 'GPU プロセスを起動中'],
  等待启动: ['Waiting to start', '시작 대기 중', '開始待ち'],
  '已有任务运行中，请等待完成或取消': [
    'A task is running. Wait for it to finish or cancel it.',
    '작업이 실행 중입니다. 완료될 때까지 기다리거나 취소하세요.',
    'タスクを実行中です。完了まで待つかキャンセルしてください。',
  ],
  该任务已经结束: ['This task has finished.', '이미 종료된 작업입니다.', 'このタスクは終了しました。'],
  '运行超时，请缩小网格': [
    'Run timed out. Reduce the grid size.',
    '실행 시간이 초과되었습니다. 그리드 크기를 줄이세요.',
    '実行がタイムアウトしました。グリッドを小さくしてください。',
  ],
  已取消回测: ['Backtest canceled', '백테스트 취소됨', 'バックテストをキャンセルしました'],
  'GPU 返回的进度与分配的任务不一致': [
    'GPU progress does not match the assigned tasks.',
    'GPU 진행 상황이 할당된 작업과 일치하지 않습니다.',
    'GPU の進捗が割り当てられたタスクと一致しません。',
  ],
  '{0} 张显卡并行回测': [
    'Running on {0} GPUs in parallel',
    'GPU {0}개에서 병렬 백테스트 중',
    'GPU {0}台で並列バックテスト中',
  ],
  显卡重复返回了回测结果: [
    'A GPU returned duplicate backtest results.',
    'GPU가 백테스트 결과를 중복으로 반환했습니다.',
    'GPU が重複するバックテスト結果を返しました。',
  ],
  '远端项目未能启动动态分配，请更新远端 Studio 或使用自动准备运行包': [
    'Dynamic scheduling failed to start on the remote project. Update remote Studio or use automatic runtime setup.',
    '원격 프로젝트에서 동적 할당을 시작하지 못했습니다. 원격 Studio를 업데이트하거나 실행 패키지 자동 준비를 사용하세요.',
    'リモートプロジェクトで動的割り当てを開始できませんでした。リモートの Studio を更新するか、実行パッケージの自動準備を使用してください。',
  ],
  '任务数量不匹配，请更新远端 Studio 或使用自动准备运行包': [
    'Task count mismatch. Update remote Studio or use automatic runtime setup.',
    '작업 수가 일치하지 않습니다. 원격 Studio를 업데이트하거나 실행 패키지를 자동으로 준비하세요.',
    'タスク数が一致しません。リモートの Studio を更新するか、実行パッケージを自動準備してください。',
  ],
  'SSH 连接中断，请检查主机指纹、账号和密码，再重新检测显卡': [
    'SSH disconnected. Check the host fingerprint, username and password, then scan for GPUs again.',
    'SSH 연결이 끊어졌습니다. 호스트 지문, 사용자 이름과 비밀번호를 확인한 후 GPU를 다시 검색하세요.',
    'SSH 接続が切れました。ホストのフィンガープリント、ユーザー名とパスワードを確認し、GPU を再検出してください。',
  ],
  '远程任务中断，请检查 SSH、项目路径、远端环境及行情文件': [
    'Remote task interrupted. Check SSH, project path, remote environment and market data files.',
    '원격 작업이 중단되었습니다. SSH, 프로젝트 경로, 원격 환경 및 시세 파일을 확인하세요.',
    'リモートタスクが中断されました。SSH、プロジェクトのパス、リモート環境、相場ファイルを確認してください。',
  ],
  'GPU 进程提前结束，请检查本机驱动、显存和服务日志': [
    'The GPU process exited early. Check local drivers, GPU memory and service logs.',
    'GPU 프로세스가 조기 종료되었습니다. 로컬 드라이버, GPU 메모리 및 서비스 로그를 확인하세요.',
    'GPU プロセスが途中で終了しました。ローカルドライバー、GPU メモリ、サービスログを確認してください。',
  ],
  已完成: ['Completed', '완료', '完了'],
  本机: ['Local', '로컬', 'ローカル'],
  回测完成: ['Backtest complete', '백테스트 완료', 'バックテスト完了'],

  // routing
  按显卡实际处理速度分批执行: [
    'Batches follow measured GPU speeds',
    '실측 GPU 처리 속도에 따라 배치 실행',
    '実測した GPU の処理速度に応じてバッチを実行',
  ],
  智能调度需要同时选择本机和自动准备的远端显卡: [
    'Smart scheduling requires local GPUs and remote GPUs with automatic setup.',
    '스마트 스케줄링에는 로컬 GPU와 자동 준비된 원격 GPU가 모두 필요합니다.',
    '自動スケジューリングにはローカル GPU と自動準備したリモート GPU の両方が必要です。',
  ],
  '预计并行更快，启用 {0} 张远端显卡': [
    'Parallel execution is expected to be faster. Using {0} remote GPU{0:s}.',
    '병렬 실행이 더 빠를 것으로 예상되어 원격 GPU {0}개를 사용합니다.',
    '並列実行のほうが速いと予測されるため、リモート GPU を{0}台使用します。',
  ],
  '预计远端传输和启动开销较高，仅用本机': [
    'Remote transfer and startup overhead is high. Using local GPUs only.',
    '원격 전송 및 시작 비용이 높을 것으로 예상되어 로컬 GPU만 사용합니다.',
    'リモート転送と起動の負荷が高いと予測されるため、ローカル GPU のみを使用します。',
  ],

  // server
  '本机没有可用的行情日历，请重新选择数据集。': [
    'No local trading calendar available. Reselect the dataset.',
    '로컬 거래 달력이 없습니다. 데이터 세트를 다시 선택하세요.',
    'ローカルの取引カレンダーがありません。データセットを選択し直してください。',
  ],
  请确认要检测的远程节点: [
    'Confirm the remote node to scan.',
    '검색할 원격 노드를 확인하세요.',
    '検出するリモートノードを確認してください。',
  ],
  要求本机同源访问: [
    'A same-origin request from this computer is required.',
    '이 기기에서 동일한 출처로 요청해야 합니다.',
    'このコンピューターからの同一オリジンのリクエストが必要です。',
  ],
  请求为空或超过大小限制: [
    'Request is empty or too large.',
    '요청이 비어 있거나 크기 제한을 초과했습니다.',
    'リクエストが空か、サイズの上限を超えています。',
  ],
  '请提交 JSON': ['Submit JSON.', 'JSON 형식으로 제출하세요.', 'JSON 形式で送信してください。'],
  请求格式无效: ['Invalid request format.', '요청 형식이 잘못되었습니다.', 'リクエストの形式が無効です。'],
  未找到所请求的资源或数据集: [
    'Requested resource or dataset not found.',
    '요청한 리소스나 데이터 세트를 찾을 수 없습니다.',
    '指定されたリソースまたはデータセットが見つかりません。',
  ],
  '服务处理失败，请查看本机服务日志': [
    'Service error. Check the local service logs.',
    '서비스 처리에 실패했습니다. 로컬 서비스 로그를 확인하세요.',
    'サービスでエラーが発生しました。ローカルのサービスログを確認してください。',
  ],

  // worker
  'CUDA 设备列表已变化，请重新检测并选择显卡': [
    'CUDA device list changed. Scan and select GPUs again.',
    'CUDA 장치 목록이 변경되었습니다. GPU를 다시 검색하고 선택하세요.',
    'CUDA デバイスの一覧が変わりました。GPU を再検出して選択してください。',
  ],
  '显存不足，请缩短回测时间或释放显存后重试': [
    'Not enough GPU memory. Shorten the backtest period or free up memory and try again.',
    'GPU 메모리가 부족합니다. 백테스트 기간을 줄이거나 메모리를 확보한 후 다시 시도하세요.',
    'GPU メモリが不足しています。期間を短くするか、メモリを解放してから再試行してください。',
  ],
  'GPU 回测失败 · {0}': [
    'GPU backtest failed · {0}',
    'GPU 백테스트 실패 · {0}',
    'GPU バックテストに失敗しました · {0}',
  ],

  // parallel
  显卡数量或任务分配无效: [
    'Invalid GPU count or task allocation.',
    'GPU 수 또는 작업 할당이 잘못되었습니다.',
    'GPU 数またはタスクの割り当てが無効です。',
  ],
  智能调度的任务分配无效: [
    'Invalid task allocation for smart scheduling.',
    '스마트 스케줄링의 작업 할당이 잘못되었습니다.',
    '自動スケジューリングのタスク割り当てが無効です。',
  ],
  '返回的参数组合与分配不一致，请核对各节点的工作台版本': [
    'Returned parameter sets differ from the allocation. Check Studio versions on all nodes.',
    '반환된 파라미터 조합이 할당과 다릅니다. 모든 노드의 Studio 버전을 확인하세요.',
    '返されたパラメーターの組み合わせが割り当てと異なります。各ノードの Studio のバージョンを確認してください。',
  ],
  显卡返回的日期或逐日结果不完整: [
    'Some dates or daily results are missing from the GPU response.',
    'GPU가 반환한 날짜 또는 일별 결과가 누락되었습니다.',
    'GPU が返した日付または日次結果が不足しています。',
  ],
  部分显卡未返回结果: [
    'Some GPUs did not return results.',
    '일부 GPU가 결과를 반환하지 않았습니다.',
    '一部の GPU が結果を返しませんでした。',
  ],
  各显卡使用的任务分配不一致: [
    'GPUs used different task allocations.',
    'GPU별 작업 할당이 일치하지 않습니다.',
    'GPU ごとにタスクの割り当てが異なります。',
  ],
  '未收到匹配的多卡结果，使用已有项目时请更新远端 Studio': [
    'No matching multi-GPU results. Update remote Studio if using an existing project.',
    '일치하는 다중 GPU 결과가 없습니다. 기존 프로젝트를 사용하는 경우 원격 Studio를 업데이트하세요.',
    '一致する複数 GPU の結果がありません。既存プロジェクトを使う場合はリモートの Studio を更新してください。',
  ],
  显卡返回的设备信息或用时无效: [
    'GPU returned invalid device information or timing.',
    'GPU가 반환한 장치 정보 또는 소요 시간이 잘못되었습니다.',
    'GPU が返したデバイス情報または処理時間が無効です。',
  ],
  显卡返回的时段数量与请求不匹配: [
    'The number of periods returned by the GPU differs from the request.',
    'GPU가 반환한 기간 수가 요청과 다릅니다.',
    'GPU が返した期間数がリクエストと異なります。',
  ],
  '各显卡使用的行情不一致，请同步数据集或改用自动准备运行包': [
    'Market data differs across GPUs. Sync datasets or use automatic runtime setup.',
    'GPU 간 시세 데이터가 다릅니다. 데이터 세트를 동기화하거나 실행 패키지를 자동으로 준비하세요.',
    'GPU 間で相場データが異なります。データセットを同期するか、実行パッケージを自動準備してください。',
  ],
  显卡返回了未分配的时段: [
    'A GPU returned an unassigned period.',
    'GPU가 할당되지 않은 기간을 반환했습니다.',
    'GPU が割り当て外の期間を返しました。',
  ],
  显卡未返回分配的时段: [
    'A GPU did not return its assigned period.',
    'GPU가 할당된 기간을 반환하지 않았습니다.',
    'GPU が割り当てられた期間を返しませんでした。',
  ],
  '时段 {0} 的交易日或基准不一致，无法合并': [
    'Trading dates or benchmarks differ in period {0}. Cannot merge results.',
    '기간 {0}의 거래일 또는 벤치마크가 달라 결과를 병합할 수 없습니다.',
    '期間 {0} の取引日またはベンチマークが異なるため、結果を統合できません。',
  ],
  '{0} 卡并行': ['{0} GPUs in parallel', 'GPU {0}개 병렬', 'GPU {0}台並列'],

  // devices
  '请在计算资源中编辑节点，重新填写 SSH 密码并保存。': [
    'Edit the node in Compute, enter the SSH password again and save.',
    '컴퓨팅 자원에서 노드를 편집하고 SSH 비밀번호를 다시 입력한 후 저장하세요.',
    '計算リソースでノードを編集し、SSH パスワードを再入力して保存してください。',
  ],
  '未检测到可用的 CUDA 显卡，请检查驱动、PyTorch 和设备可见性。': [
    'No CUDA GPU detected. Check drivers, PyTorch and device visibility.',
    '사용 가능한 CUDA GPU가 없습니다. 드라이버, PyTorch와 장치 표시 설정을 확인하세요.',
    '利用可能な CUDA 対応 GPU が見つかりません。ドライバー、PyTorch、デバイスの可視性を確認してください。',
  ],
  '未检测到可用的 CUDA 显卡，请检查驱动、PyTorch 和设备可见性。支持计算能力 8.0 及以上，7.5 为实验支持。': [
    'No CUDA GPU detected. Check drivers, PyTorch and device visibility. Supports compute capability 8.0 or later, with experimental support for 7.5.',
    '사용 가능한 CUDA GPU가 없습니다. 드라이버, PyTorch와 장치 표시 설정을 확인하세요. 컴퓨팅 기능 8.0 이상을 지원하며 7.5는 실험적으로 지원합니다.',
    '利用可能な CUDA 対応 GPU が見つかりません。ドライバー、PyTorch、デバイスの可視性を確認してください。コンピュート能力 8.0 以上に対応しています。7.5 は試験的な対応です。',
  ],
  '未检测到可用的 CUDA 显卡，请检查驱动、PyTorch 和设备可见性。要求计算能力 8.0 及以上。': [
    'No CUDA GPU detected. Check drivers, PyTorch and device visibility. Compute capability 8.0 or later is required.',
    '사용 가능한 CUDA GPU가 없습니다. 드라이버, PyTorch와 장치 표시 설정을 확인하세요. 컴퓨팅 기능 8.0 이상이 필요합니다.',
    '利用可能な CUDA 対応 GPU が見つかりません。ドライバー、PyTorch、デバイスの可視性を確認してください。コンピュート能力 8.0 以上が必要です。',
  ],
  '远端系统已变化，请重新检测并确认运行环境': [
    'Remote OS changed. Scan again and confirm the runtime environment.',
    '원격 운영 체제가 바뀌었습니다. 다시 검색하고 실행 환경을 확인하세요.',
    'リモート OS が変わりました。再検出して実行環境を確認してください。',
  ],
  节点配置不完整: [
    'Incomplete node settings.',
    '노드 설정이 완료되지 않았습니다.',
    'ノードの設定が不足しています。',
  ],
  '节点名称应为 1 到 40 个字符': [
    'Node name must contain 1 to 40 characters.',
    '노드 이름은 1~40자로 입력하세요.',
    'ノード名は1～40文字で入力してください。',
  ],
  '请填写 SSH 别名或 user@host，密码请在单独的输入框填写': [
    'Enter an SSH alias or user@host. Enter the password in its own field.',
    'SSH 별칭 또는 user@host를 입력하세요. 비밀번호는 별도 입력란에 입력하세요.',
    'SSH エイリアスまたは user@host を入力してください。パスワードは専用欄に入力します。',
  ],
  'SSH 端口应为 1 至 65535 的整数': [
    'SSH port must be an integer from 1 to 65535.',
    'SSH 포트는 1~65535 사이의 정수여야 합니다.',
    'SSH ポートは1～65535の整数で指定してください。',
  ],
  '请选择 SSH 密钥或密码认证': [
    'Choose SSH key or password authentication.',
    'SSH 키 또는 비밀번호 인증을 선택하세요.',
    'SSH 鍵またはパスワード認証を選択してください。',
  ],
  请选择自动准备或已有项目: [
    'Choose automatic setup or an existing project.',
    '자동 준비 또는 기존 프로젝트를 선택하세요.',
    '自動セットアップまたは既存のプロジェクトを選択してください。',
  ],
  '请填写远端项目绝对路径，最多 256 个字符': [
    'Enter the absolute path to the remote project, up to 256 characters.',
    '원격 프로젝트의 절대 경로를 256자 이내로 입력하세요.',
    'リモートプロジェクトの絶対パスを256文字以内で入力してください。',
  ],
  '远端系统请选择 Linux 或 Windows': [
    'Choose Linux or Windows for the remote OS.',
    '원격 운영 체제는 Linux 또는 Windows를 선택하세요.',
    'リモート OS に Linux または Windows を選択してください。',
  ],
  远端系统与项目路径不匹配: [
    'Remote OS and project path do not match.',
    '원격 운영 체제와 프로젝트 경로가 일치하지 않습니다.',
    'リモート OS とプロジェクトパスが一致しません。',
  ],
  'Windows 自动准备无需填写项目路径，请清空路径或选择已有项目': [
    'For automatic setup on Windows, clear the project path or select an existing project.',
    'Windows 자동 준비에는 프로젝트 경로가 필요 없습니다. 경로를 지우거나 기존 프로젝트를 선택하세요.',
    'Windows の自動セットアップにプロジェクトパスは不要です。パスを空にするか既存のプロジェクトを選択してください。',
  ],
  '请填写 Windows 项目绝对路径，例如 D:\\Quant Research\\Sandevistan': [
    'Enter an absolute Windows project path, e.g. D:\\Quant Research\\Sandevistan',
    'Windows 프로젝트의 절대 경로를 입력하세요. 예: D:\\Quant Research\\Sandevistan',
    'Windows プロジェクトの絶対パスを入力してください。例 D:\\Quant Research\\Sandevistan',
  ],
  '请填写远端项目绝对路径，例如 /opt/Sandevistan 或 D:\\Sandevistan': [
    'Enter an absolute remote project path, e.g. /opt/Sandevistan or D:\\Sandevistan',
    '원격 프로젝트의 절대 경로를 입력하세요. 예: /opt/Sandevistan 또는 D:\\Sandevistan',
    'リモートプロジェクトの絶対パスを入力してください。例 /opt/Sandevistan または D:\\Sandevistan',
  ],
  请选择是否在本机记住密码: [
    'Choose whether to remember the password locally.',
    '이 기기에 비밀번호를 저장할지 선택하세요.',
    'このデバイスにパスワードを保存するか選択してください。',
  ],
  未找到该远程节点: [
    'Remote node not found.',
    '원격 노드를 찾을 수 없습니다.',
    'リモートノードが見つかりません。',
  ],
  '该主机和端口已保存，请编辑已有节点': [
    'This host and port are already saved. Edit the existing node.',
    '이미 저장된 호스트와 포트입니다. 기존 노드를 편집하세요.',
    'このホストとポートは保存済みです。既存のノードを編集してください。',
  ],
  '请填写此主机和账号的 SSH 密码': [
    'Enter the SSH password for this host and account.',
    '이 호스트와 계정의 SSH 비밀번호를 입력하세요.',
    'このホストとアカウントの SSH パスワードを入力してください。',
  ],
  '使用 SSH 密钥时请勿提交密码': [
    'Leave the password blank when using an SSH key.',
    'SSH 키를 사용할 때는 비밀번호를 비워 두세요.',
    'SSH 鍵を使用する場合はパスワードを空にしてください。',
  ],
  '无法读取 SSH 别名，请在本机检查 ssh -G colab': [
    'Could not read the SSH alias. Check ssh -G colab on this computer.',
    'SSH 별칭을 읽을 수 없습니다. 이 기기에서 ssh -G colab을 확인하세요.',
    'SSH エイリアスを読み取れません。ローカルで ssh -G colab を確認してください。',
  ],
  '请核对 Colab 的 SSH 别名、会话名、专用密钥和主机指纹设置': [
    'Check the Colab SSH alias, session name, dedicated key and host fingerprint settings.',
    'Colab SSH 별칭, 세션 이름, 전용 키 및 호스트 지문 설정을 확인하세요.',
    'Colab の SSH エイリアス、セッション名、専用鍵、ホストのフィンガープリント設定を確認してください。',
  ],
  请重新检测显卡并确认使用远端运行包: [
    'Scan for GPUs again and confirm use of the remote runtime.',
    'GPU를 다시 검색하고 원격 실행 패키지 사용을 확인하세요.',
    'GPU を再検出し、リモート実行パッケージの使用を確認してください。',
  ],
  '远端 NVIDIA 驱动与 NVML 库版本不匹配': [
    'Remote NVIDIA driver and NVML versions do not match.',
    '원격 NVIDIA 드라이버와 NVML 버전이 일치하지 않습니다.',
    'リモートの NVIDIA ドライバーと NVML のバージョンが一致しません。',
  ],
  '远端 nvidia-smi 不可用': [
    'Remote nvidia-smi is unavailable.',
    '원격 nvidia-smi를 사용할 수 없습니다.',
    'リモートで nvidia-smi を利用できません。',
  ],
  'Colab 连接超时。新实例可能还在启动，请稍后重新检测。': [
    'Colab connection timed out. A new instance may still be starting. Scan again later.',
    'Colab 연결 시간이 초과되었습니다. 새 인스턴스가 시작 중일 수 있습니다. 잠시 후 다시 검색하세요.',
    'Colab 接続がタイムアウトしました。新しいインスタンスの起動中かもしれません。しばらくしてから再検出してください。',
  ],
  '未找到 colab 会话。请在本机运行 colab sessions，确认已登录并有名为 colab 的 GPU 会话。': [
    'Colab session not found. Run colab sessions locally and check that you are signed in with a GPU session named colab.',
    'Colab 세션을 찾을 수 없습니다. 로컬에서 colab sessions를 실행하여 로그인 상태와 colab이라는 GPU 세션을 확인하세요.',
    'Colab セッションが見つかりません。ローカルで colab sessions を実行し、ログイン状態と colab という名前の GPU セッションを確認してください。',
  ],
  'Colab 连接失败，请检查 colab sessions、SSH 密钥和会话状态。': [
    'Could not connect to Colab. Check colab sessions, your SSH key and session status.',
    'Colab에 연결할 수 없습니다. colab sessions, SSH 키와 세션 상태를 확인하세요.',
    'Colab に接続できません。colab sessions、SSH 鍵、セッション状態を確認してください。',
  ],
  '检测超时，请检查网络和 SSH 端口': [
    'Scan timed out. Check the network and SSH port.',
    '검색 시간이 초과되었습니다. 네트워크와 SSH 포트를 확인하세요.',
    '検出がタイムアウトしました。ネットワークと SSH ポートを確認してください。',
  ],
  'Windows 检测失败，请检查 SSH 默认终端 cmd.exe、PowerShell 5.1 和 NVIDIA 驱动。': [
    'Windows scan failed. Check the default SSH shell (cmd.exe), PowerShell 5.1 and NVIDIA driver.',
    'Windows 검색에 실패했습니다. SSH 기본 셸(cmd.exe), PowerShell 5.1 및 NVIDIA 드라이버를 확인하세요.',
    'Windows の検出に失敗しました。SSH の既定シェル（cmd.exe）、PowerShell 5.1、NVIDIA ドライバーを確認してください。',
  ],
  'SSH 已连接，{0}，CUDA 查询也失败了。请检查 Python 3 和显卡驱动。': [
    'SSH connected. {0} The CUDA query also failed. Check Python 3 and the GPU driver.',
    'SSH에 연결되었습니다. {0} CUDA 조회도 실패했습니다. Python 3 및 GPU 드라이버를 확인하세요.',
    'SSH に接続しました。{0}CUDA の照会にも失敗しました。Python 3 と GPU ドライバーを確認してください。',
  ],
  'SSH 已连接，{0}。请检查远端 NVIDIA 驱动。': [
    'SSH connected. {0} Check the remote NVIDIA driver.',
    'SSH에 연결되었습니다. {0} 원격 NVIDIA 드라이버를 확인하세요.',
    'SSH に接続しました。{0}リモートの NVIDIA ドライバーを確認してください。',
  ],
  '主机指纹验证失败，请先在本机核对 SSH 主机指纹': [
    'Host fingerprint verification failed. Check the SSH host fingerprint locally.',
    '호스트 지문 확인에 실패했습니다. 로컬에서 SSH 호스트 지문을 확인하세요.',
    'ホストのフィンガープリントの検証に失敗しました。ローカルで SSH ホストのフィンガープリントを確認してください。',
  ],
  'SSH 认证失败，请检查账号、密码及远端是否允许密码登录': [
    'SSH authentication failed. Check the account, password and whether the host allows password login.',
    'SSH 인증에 실패했습니다. 계정, 비밀번호 및 원격 호스트의 비밀번호 로그인 허용 여부를 확인하세요.',
    'SSH 認証に失敗しました。アカウント、パスワード、リモートでパスワードログインが許可されているかを確認してください。',
  ],
  'SSH 密钥认证失败，请检查密钥或编辑节点改用密码登录': [
    'SSH key authentication failed. Check the key or edit the node to use a password.',
    'SSH 키 인증에 실패했습니다. 키를 확인하거나 노드를 편집하여 비밀번호 로그인을 사용하세요.',
    'SSH 鍵認証に失敗しました。鍵を確認するか、ノードを編集してパスワード認証に変更してください。',
  ],
  'SSH 连接失败，请检查主机、端口和网络': [
    'SSH connection failed. Check the host, port and network.',
    'SSH 연결에 실패했습니다. 호스트, 포트와 네트워크를 확인하세요.',
    'SSH 接続に失敗しました。ホスト、ポート、ネットワークを確認してください。',
  ],
  '未找到 Colab CLI，请检查本机安装和 SSH 代理路径': [
    'Colab CLI not found. Check the local installation and SSH proxy path.',
    'Colab CLI를 찾을 수 없습니다. 로컬 설치 및 SSH 프록시 경로를 확인하세요.',
    'Colab CLI が見つかりません。ローカルのインストールと SSH プロキシのパスを確認してください。',
  ],
  '无法启动 SSH，请检查本机 OpenSSH 和临时目录权限': [
    'Could not start SSH. Check local OpenSSH and temporary directory permissions.',
    'SSH를 시작할 수 없습니다. 로컬 OpenSSH와 임시 디렉터리 권한을 확인하세요.',
    'SSH を起動できません。ローカルの OpenSSH と一時ディレクトリの権限を確認してください。',
  ],
  'SSH 已连接，但未检测到可见的 NVIDIA 显卡': [
    'SSH connected, but no visible NVIDIA GPUs were detected.',
    'SSH에 연결되었지만 표시되는 NVIDIA GPU가 없습니다.',
    'SSH に接続しましたが、利用可能な NVIDIA GPU が見つかりません。',
  ],
  '找不到远端目录 {0}，请编辑节点并填写实际项目路径。': [
    'Remote directory {0} not found. Edit the node and enter the correct project path.',
    '원격 디렉터리 {0}을(를) 찾을 수 없습니다. 노드를 편집하여 실제 프로젝트 경로를 입력하세요.',
    'リモートディレクトリ {0} が見つかりません。ノードを編集して正しいプロジェクトパスを入力してください。',
  ],
  '远端目录缺少 studio/worker.py，请选择包含同版 Studio 的项目目录。': [
    'Remote directory is missing studio/worker.py. Select a project with the same Studio version.',
    '원격 디렉터리에 studio/worker.py가 없습니다. 동일한 Studio 버전이 있는 프로젝트를 선택하세요.',
    'リモートディレクトリに studio/worker.py がありません。同じバージョンの Studio があるプロジェクトを選択してください。',
  ],
  '远端项目的 .venv/bin/python 不可用，请检查虚拟环境。': [
    'Remote .venv/bin/python unavailable. Check the virtual environment.',
    '원격 프로젝트의 .venv/bin/python을 사용할 수 없습니다. 가상 환경을 확인하세요.',
    'リモートプロジェクトの .venv/bin/python が利用できません。仮想環境を確認してください。',
  ],
  '自动准备需要 Windows x64 节点。': [
    'Automatic setup requires a Windows x64 node.',
    '자동 준비에는 Windows x64 노드가 필요합니다.',
    '自動セットアップには Windows x64 ノードが必要です。',
  ],
  '自动准备需要 Linux x86_64 节点。': [
    'Automatic setup requires a Linux x86_64 node.',
    '자동 준비에는 Linux x86_64 노드가 필요합니다.',
    '自動セットアップには Linux x86_64 ノードが必要です。',
  ],
  '自动准备需要 Windows PowerShell 5.1。': [
    'Automatic setup requires Windows PowerShell 5.1.',
    '자동 준비에는 Windows PowerShell 5.1이 필요합니다.',
    '自動セットアップには Windows PowerShell 5.1 が必要です。',
  ],
  '自动准备需要远端提供 sha256sum、mktemp、head 和 mv。': [
    'Automatic setup requires sha256sum, mktemp, head and mv on the remote host.',
    '자동 준비를 위해 원격 호스트에 sha256sum, mktemp, head 및 mv가 필요합니다.',
    '自動セットアップにはリモートホストに sha256sum、mktemp、head、mv が必要です。',
  ],
  '{0}。已通过 CUDA 识别显卡，实时监控数据暂不可用。': [
    '{0} GPUs were detected via CUDA. Live monitoring is temporarily unavailable.',
    '{0} CUDA로 GPU를 확인했습니다. 현재 실시간 모니터링을 사용할 수 없습니다.',
    '{0}CUDA で GPU を検出しました。リアルタイム監視は一時的に利用できません。',
  ],

  // remote_package
  不支持的远端运行环境: [
    'Unsupported remote runtime environment.',
    '지원되지 않는 원격 실행 환경입니다.',
    'リモート実行環境がサポートされていません。',
  ],
  '该节点仅使用已有项目，请重新检测': [
    'This node only supports an existing project. Scan again.',
    '이 노드는 기존 프로젝트만 지원합니다. 다시 검색하세요.',
    'このノードは既存のプロジェクトのみ使用できます。再検出してください。',
  ],
  '远端显卡顺序已变化，请重新检测并选择显卡': [
    'Remote GPU order changed. Scan and select GPUs again.',
    '원격 GPU 순서가 변경되었습니다. GPU를 다시 검색하고 선택하세요.',
    'リモート GPU の順序が変わりました。再検出して選択し直してください。',
  ],
  '远端轻量运行包需要计算能力 7.5 及以上': [
    'The remote lightweight runtime requires compute capability 7.5 or later.',
    '원격 경량 실행 패키지에는 컴퓨팅 기능 7.5 이상이 필요합니다.',
    'リモート軽量実行パッケージにはコンピュート能力 7.5 以上が必要です。',
  ],
  '编译 Windows 运行包失败，请检查本机 MinGW-w64 x86-64 GCC 和 binutils': [
    'Windows runtime build failed. Check local MinGW-w64 x86-64 GCC and binutils.',
    'Windows 실행 패키지 빌드에 실패했습니다. 로컬 MinGW-w64 x86-64 GCC와 binutils를 확인하세요.',
    'Windows 実行パッケージのビルドに失敗しました。ローカルの MinGW-w64 x86-64 GCC と binutils を確認してください。',
  ],
  '本机编译运行包失败，请检查编译器和 Sandevistan 安装': [
    'Local runtime build failed. Check the compiler and Sandevistan installation.',
    '로컬 실행 패키지 빌드에 실패했습니다. 컴파일러와 Sandevistan 설치를 확인하세요.',
    'ローカル実行パッケージのビルドに失敗しました。コンパイラーと Sandevistan のインストールを確認してください。',
  ],
  'SSH 认证失败，请检查账号、登录方式和主机指纹': [
    'SSH authentication failed. Check the account, login method and host fingerprint.',
    'SSH 인증에 실패했습니다. 계정, 로그인 방식 및 호스트 지문을 확인하세요.',
    'SSH 認証に失敗しました。アカウント、ログイン方法、ホストのフィンガープリントを確認してください。',
  ],
  'Linux 用户缓存目录': [
    'Linux user cache directory',
    'Linux 사용자 캐시 디렉터리',
    'Linux ユーザーのキャッシュディレクトリ',
  ],
  '远端运行包启动或执行失败，请检查 SSH、{0}的写入与执行权限和 NVIDIA 驱动': [
    'Remote runtime failed to start or run. Check SSH, write and execute permissions for {0}, and the NVIDIA driver.',
    '원격 실행 패키지 시작 또는 실행에 실패했습니다. SSH, {0}의 쓰기 및 실행 권한과 NVIDIA 드라이버를 확인하세요.',
    'リモート実行パッケージを起動または実行できません。SSH、{0} の書き込み権限と実行権限、NVIDIA ドライバーを確認してください。',
  ],

  // ssh_credentials
  '本机凭据库不可用，请解锁系统密钥环后重试，或取消勾选「在本机记住密码」。': [
    'Local credential store unavailable. Unlock the system keyring and retry, or clear “Remember password on this device”.',
    '로컬 자격 증명 저장소를 사용할 수 없습니다. 시스템 키링을 잠금 해제하고 다시 시도하거나 비밀번호 저장을 해제하세요.',
    'ローカルの資格情報ストアを利用できません。システムのキーリングを解除して再試行するか、パスワードの保存をオフにしてください。',
  ],

  // ssh_askpass
  '请填写有效的 SSH 密码，不支持换行或空字符': [
    'Enter a valid SSH password without line breaks or null characters.',
    '줄 바꿈이나 널 문자가 없는 유효한 SSH 비밀번호를 입력하세요.',
    '改行やヌル文字を含まない有効な SSH パスワードを入力してください。',
  ],
  'SSH 密码包含无效字符': [
    'SSH password contains invalid characters.',
    'SSH 비밀번호에 잘못된 문자가 포함되어 있습니다.',
    'SSH パスワードに無効な文字が含まれています。',
  ],
  'SSH 密码的 UTF-8 长度不能超过 1023 字节': [
    'SSH password must not exceed 1,023 UTF-8 bytes.',
    'SSH 비밀번호는 UTF-8 기준 1,023바이트 이하여야 합니다.',
    'SSH パスワードは UTF-8 で1,023バイト以内にしてください。',
  ],

  // ai_settings
  '请填写 API 服务地址': [
    'Enter the API service URL.',
    'API 서비스 주소를 입력하세요.',
    'API サービスの URL を入力してください。',
  ],
  '服务地址不能包含空格、查询参数或片段，请将密钥填在单独的输入框': [
    'The service URL cannot include spaces, query parameters or fragments. Enter the key separately.',
    '서비스 주소에는 공백, 쿼리 파라미터 또는 프래그먼트가 포함될 수 없습니다. 키는 별도로 입력하세요.',
    'サービス URL に空白、クエリパラメーター、フラグメントは使えません。キーは別の欄に入力してください。',
  ],
  '请检查 API 服务地址和端口': [
    'Check the API URL and port.',
    'API 주소와 포트를 확인하세요.',
    'API サービスの URL とポートを確認してください。',
  ],
  '请填写有效的服务地址，不要在地址中加入账号或密钥': [
    'Enter a valid service URL without an account or key.',
    '계정이나 키가 포함되지 않은 유효한 서비스 주소를 입력하세요.',
    'アカウントやキーを含まない有効なサービス URL を入力してください。',
  ],
  '请检查 IPv6 地址和端口': [
    'Check the IPv6 address and port.',
    'IPv6 주소와 포트를 확인하세요.',
    'IPv6 アドレスとポートを確認してください。',
  ],
  '模型地址应使用 HTTPS 或本机回环地址': [
    'Use HTTPS or a local loopback address for the model service.',
    '모델 서비스에 HTTPS 또는 로컬 루프백 주소를 사용하세요.',
    'モデルサービスには HTTPS またはローカルのループバックアドレスを使用してください。',
  ],
  '请检查 API 服务的主机名': [
    'Check the API hostname.',
    'API 호스트 이름을 확인하세요.',
    'API ホスト名を確認してください。',
  ],
  '请填写有效的模型 ID，最多 256 个字符': [
    'Enter a valid model ID of up to 256 characters.',
    '유효한 모델 ID를 256자 이내로 입력하세요.',
    '有効なモデル ID を256文字以内で入力してください。',
  ],
  '请直接填写 API 密钥，不要包含空格、换行或 Bearer 前缀': [
    'Enter the API key without spaces, line breaks or the Bearer prefix.',
    '공백, 줄 바꿈 또는 Bearer 접두사 없이 API 키를 입력하세요.',
    '空白、改行、先頭の Bearer を含めず API キーを入力してください。',
  ],
  '环境密钥已不可用，请重新填写或移除本机配置': [
    'The environment key is unavailable. Enter it again or remove local settings.',
    '환경 변수의 키를 사용할 수 없습니다. 다시 입력하거나 로컬 설정을 삭제하세요.',
    '環境変数のキーが利用できません。再入力するかローカル設定を削除してください。',
  ],
  '无法读取本机 API 配置，请重新保存或移除配置': [
    'Could not read local API settings. Save them again or remove them.',
    '로컬 API 설정을 읽을 수 없습니다. 다시 저장하거나 삭제하세요.',
    'ローカルの API 設定を読み取れません。再保存するか削除してください。',
  ],
  'API 设置已更改，请重新打开设置并确认服务地址': [
    'API settings changed. Reopen settings and confirm the service URL.',
    'API 설정이 변경되었습니다. 설정을 다시 열고 서비스 주소를 확인하세요.',
    'API 設定が変わりました。設定を開き直してサービス URL を確認してください。',
  ],
  '请先在 API 设置中配置模型服务': [
    'Configure a model service in API settings first.',
    '먼저 API 설정에서 모델 서비스를 구성하세요.',
    '先に API 設定でモデルサービスを設定してください。',
  ],
  '服务地址已更改，不能沿用原密钥。请填写新密钥或选择无密钥': [
    'The URL changed, so the old key cannot be reused. Enter a new key or choose no key.',
    '주소가 바뀌어 기존 키를 사용할 수 없습니다. 새 키를 입력하거나 키 없음을 선택하세요.',
    'URL が変わったため以前のキーは使用できません。新しいキーを入力するか、キーなしを選択してください。',
  ],
  '保存失败，请检查本机用户凭据和工作台目录的写入权限': [
    'Could not save. Check local user credentials and write permissions for the Studio folder.',
    '저장할 수 없습니다. 로컬 사용자 자격 증명 및 Studio 폴더의 쓰기 권한을 확인하세요.',
    '保存できません。ローカルのユーザー資格情報と Studio フォルダーの書き込み権限を確認してください。',
  ],
  '移除配置失败，请检查本机工作台目录的写入权限': [
    'Could not remove settings. Check write permissions for the local Studio folder.',
    '설정을 삭제할 수 없습니다. 로컬 Studio 폴더의 쓰기 권한을 확인하세요.',
    '設定を削除できません。ローカル Studio フォルダーの書き込み権限を確認してください。',
  ],

  // assistant
  '本地语义模型需要可用的 CUDA 显卡': [
    'The local semantic model requires a CUDA GPU.',
    '로컬 의미 분석 모델에는 CUDA GPU가 필요합니다.',
    'ローカルの意味解析モデルには CUDA 対応 GPU が必要です。',
  ],
  '请安装本地模型依赖，然后重启服务': [
    'Install the local model dependencies and restart the service.',
    '로컬 모델 종속성을 설치하고 서비스를 다시 시작하세요.',
    'ローカルモデルの依存パッケージをインストールしてサービスを再起動してください。',
  ],
  '报告中没有所选时段，请重新选择': [
    'The selected period is missing from the report. Select another period.',
    '보고서에 선택한 기간이 없습니다. 다른 기간을 선택하세요.',
    'レポートに選択した期間がありません。選び直してください。',
  ],
  无有效值: ['N/A', '값 없음', '有効な値なし'],
  '还没有可供分析的报告。请先运行回测，或从记录里打开一次已完成的回测。': [
    'No report to analyze yet. Run a backtest or open a completed one from History.',
    '분석할 보고서가 없습니다. 백테스트를 실행하거나 기록에서 완료된 백테스트를 여세요.',
    '分析できるレポートがありません。バックテストを実行するか、履歴から完了済みのものを開いてください。',
  ],
  夏普比率: ['Sharpe ratio', '샤프 지수', 'シャープレシオ'],
  回撤: ['drawdown', '낙폭', '下落率'],
  最大回撤: ['maximum drawdown', '최대 낙폭', '最大下落率'],
  收益: ['return', '수익률', 'リターン'],
  累计收益: ['cumulative return', '누적 수익률', '累積収益率'],
  '{0} 可在副本中试用，保留原策略。': [
    '{0} Try this in a copy to keep the original strategy.',
    '{0} 원본 전략을 유지하면서 복사본에서 시험해 보세요.',
    '{0}元の戦略を残したまま、コピーで試せます。',
  ],
  '公式还没有网格轴。可将窗口数字改成 window，再添加同名参数。': [
    'This formula has no grid axes. Replace a window length with window and add a parameter with that name.',
    '수식에 그리드 축이 없습니다. 기간 숫자를 window로 바꾸고 같은 이름의 파라미터를 추가하세요.',
    'この式にはグリッド軸がありません。期間の数値を window に置き換え、同名のパラメーターを追加してください。',
  ],
  '当前网格不适合整体加密，建议先减少一个维度的候选值，再在相邻窗口间补点。': [
    'Avoid refining the whole grid at once. Reduce the values on one axis, then add points between adjacent windows.',
    '전체 그리드의 간격을 한 번에 좁히기는 어렵습니다. 한 축의 후보 값을 줄인 뒤 인접한 기간 사이에 값을 추가하세요.',
    'グリッド全体を一度に細かくするのは難しそうです。1つの軸で候補を減らし、隣り合う期間の間に値を追加してください。',
  ],
  '建议在现有取值间补点，组合从 {0} 组增加到 {1} 组。比较相邻参数的表现，检查是否只有单个尖峰。': [
    'Add intermediate values to increase the number of sets from {0} to {1}. Compare neighboring sets to see if one result stands out in isolation.',
    '중간값을 추가하면 조합 수가 {0}개에서 {1}개로 늘어납니다. 인접한 파라미터의 성과를 비교해 한 지점에서만 성과가 튀는지 확인하세요.',
    '中間値を追加すると組み合わせが{0}通りから{1}通りに増えます。隣接する組み合わせの成績を比較し、1点だけ突出していないか確認してください。',
  ],
  '已按你的要求整理配置。应用后请重新运行，旧报告将继续保留。': [
    'The requested changes are ready to review. Run the backtest again after applying them. Your previous report will be kept.',
    '요청한 설정을 준비했습니다. 적용 후 백테스트를 다시 실행하세요. 이전 보고서는 유지됩니다.',
    'ご要望の設定を用意しました。適用後に再実行してください。以前のレポートは保持されます。',
  ],
  '请先运行一次回测，或从记录中打开一份报告。': [
    'Run a backtest first or open a report from History.',
    '먼저 백테스트를 실행하거나 기록에서 보고서를 여세요.',
    '先にバックテストを実行するか、履歴からレポートを開いてください。',
  ],
  '参数热图可以固定其他参数，对比不同窗口和权重下各组合的表现。': [
    'Use the parameter heatmap to compare windows and weights while holding other parameters fixed.',
    '파라미터 히트맵에서 다른 파라미터를 고정하고 기간과 가중치에 따른 성과를 비교할 수 있습니다.',
    'パラメーターのヒートマップでは、他の条件を固定して期間と重みごとの成績を比較できます。',
  ],
  '发现问题 · {0}。可在算子库核对可用函数和参数。': [
    'Issue found · {0} Check the operator library for available functions and arguments.',
    '문제 발견 · {0} 연산자 목록에서 사용 가능한 함수와 인수를 확인하세요.',
    '問題が見つかりました · {0}演算子一覧で使用できる関数と引数を確認してください。',
  ],
  '语法检查通过。使用 {0}，共 {1} 组，因子本身至少预热 {2} 期。': [
    'Syntax check passed. Fields used: {0}. {1} set{1:s}. The factor needs at least {2} warm-up period{2:s}.',
    '구문 검사를 통과했습니다. 사용 필드: {0}. 총 {1}개 조합이며 팩터에 최소 {2}개 기간의 준비 데이터가 필요합니다.',
    '構文チェックに合格しました。使用列は {0}、組み合わせは{1}通りです。ファクターの準備期間は最低{2}期です。',
  ],
  '当前是同收盘成交假设，可设置 1 日滞后再对照。': [
    'This assumes execution at the same close. Compare against a one-day signal lag.',
    '현재는 당일 종가 체결을 가정합니다. 신호를 하루 지연시켜 비교해 보세요.',
    '現在は同日の終値での約定を想定しています。シグナルを1日遅らせて比較してください。',
  ],
  '在回测配置中选择数据集、日期、交易费用和持仓规则，支持导入本地 CSV。': [
    'Choose your dataset, dates, trading fees and holdings in backtest settings. You can also import a local CSV.',
    '백테스트 설정에서 데이터 세트, 날짜, 거래 수수료와 보유 규칙을 선택하세요. 로컬 CSV도 가져올 수 있습니다.',
    'バックテスト設定でデータセット、日付、取引コスト、保有ルールを選択します。ローカル CSV も取り込めます。',
  ],
  '可以在计算资源页刷新本机显卡或登记 SSH 节点。保存节点不会触发远程连接。': [
    'Refresh local GPUs or register an SSH node on the Compute page. Saving a node does not start a remote connection.',
    '컴퓨팅 자원에서 로컬 GPU를 새로 고치거나 SSH 노드를 등록할 수 있습니다. 노드를 저장해도 원격 연결은 시작되지 않습니다.',
    '計算リソースでローカル GPU を更新したり SSH ノードを登録したりできます。ノードの保存時にリモート接続は行いません。',
  ],
  '请核对参数和计算设备。打开运行确认后，由你决定是否提交。': [
    'Review parameters and compute devices. You can decide whether to submit in the run confirmation dialog.',
    '파라미터와 연산 장치를 확인하세요. 실행 확인 창에서 제출 여부를 결정할 수 있습니다.',
    'パラメーターと計算デバイスを確認してください。実行確認画面で送信するかどうかを決められます。',
  ],
  '可以按策略名称搜索历史回测，再恢复当时的代码与网格。': [
    'Search backtests by strategy name, then restore the code and grid from a past run.',
    '전략 이름으로 백테스트 기록을 검색한 뒤 당시 코드와 그리드를 복원할 수 있습니다.',
    '戦略名でバックテスト履歴を検索し、当時のコードとグリッドを復元できます。',
  ],
  '可以下载当前报告的完整参数网格与绩效字段。': [
    'You can download the full parameter grid and performance metrics for this report.',
    '현재 보고서의 전체 파라미터 그리드와 성과 지표를 다운로드할 수 있습니다.',
    '現在のレポートの全パラメーターグリッドと成績指標をダウンロードできます。',
  ],
  '我可以解释因子、分析当前回测、调整参数或生成策略。试试“写一个低波动因子”或“每 10 天调仓”。': [
    'I can explain factors, analyze backtests, adjust parameters or create strategies. Try a suggestion or ask the local model in Chinese.',
    '팩터 설명, 백테스트 분석, 파라미터 조정 또는 전략 생성이 가능합니다. 추천 질문을 선택하거나 로컬 모델에 중국어로 질문해 보세요.',
    'ファクターの説明、バックテストの分析、パラメーターの調整、戦略の作成ができます。候補を選ぶか、ローカルモデルに中国語で質問してください。',
  ],
  '服务返回重定向，请直接填写最终服务地址': [
    'Service redirected the request. Enter the final service URL directly.',
    '서비스가 요청을 리디렉션했습니다. 최종 서비스 주소를 직접 입력하세요.',
    'サービスがリダイレクトを返しました。最終的なサービス URL を直接入力してください。',
  ],
  '认证失败，请检查 API 密钥和模型访问权限': [
    'Authentication failed. Check the API key and model access.',
    '인증에 실패했습니다. API 키와 모델 접근 권한을 확인하세요.',
    '認証に失敗しました。API キーとモデルへのアクセス権を確認してください。',
  ],
  '请求过于频繁或额度不足，请检查服务额度后重试': [
    'Rate limit or quota exceeded. Check the service quota and try again.',
    '요청 한도 또는 할당량을 초과했습니다. 서비스 할당량을 확인하고 다시 시도하세요.',
    'リクエスト頻度または利用枠の上限に達しました。利用枠を確認して再試行してください。',
  ],
  '未找到模型列表，请检查服务地址或手动填写模型 ID': [
    'Model list unavailable. Check the URL or enter the model ID manually.',
    '모델 목록을 찾을 수 없습니다. 주소를 확인하거나 모델 ID를 직접 입력하세요.',
    'モデル一覧が見つかりません。URL を確認するかモデル ID を手動で入力してください。',
  ],
  '找不到接口或模型，请检查服务地址和模型 ID': [
    'Endpoint or model not found. Check the service URL and model ID.',
    '엔드포인트 또는 모델을 찾을 수 없습니다. 서비스 주소와 모델 ID를 확인하세요.',
    'エンドポイントまたはモデルが見つかりません。サービス URL とモデル ID を確認してください。',
  ],
  '模型服务返回 HTTP {0}，请检查接口与模型配置': [
    'Model service returned HTTP {0}. Check the endpoint and model settings.',
    '모델 서비스가 HTTP {0}을 반환했습니다. 엔드포인트 및 모델 설정을 확인하세요.',
    'モデルサービスが HTTP {0} を返しました。エンドポイントとモデル設定を確認してください。',
  ],
  '模型服务响应超时，请稍后重试': [
    'Model service timed out. Try again later.',
    '모델 서비스 응답 시간이 초과되었습니다. 잠시 후 다시 시도하세요.',
    'モデルサービスがタイムアウトしました。しばらくしてから再試行してください。',
  ],
  '无法连接模型服务，请检查服务地址、网络和证书': [
    'Could not reach the model service. Check the URL, network and certificate.',
    '모델 서비스에 연결할 수 없습니다. 주소, 네트워크 및 인증서를 확인하세요.',
    'モデルサービスに接続できません。URL、ネットワーク、証明書を確認してください。',
  ],
  模型服务返回的数据过大: [
    'Model service response is too large.',
    '모델 서비스 응답이 너무 큽니다.',
    'モデルサービスの応答が大きすぎます。',
  ],
  '模型服务没有返回 JSON，请检查服务地址和接口格式': [
    'The model service did not return JSON. Check the URL and endpoint format.',
    '모델 서비스가 JSON을 반환하지 않았습니다. 서비스 주소와 인터페이스 형식을 확인하세요.',
    'モデルサービスから JSON が返されませんでした。URL と API 形式を確認してください。',
  ],
  '未获取到可用模型，请手动填写模型 ID': [
    'No models available. Enter a model ID manually.',
    '사용 가능한 모델이 없습니다. 모델 ID를 직접 입력하세요.',
    '利用可能なモデルがありません。モデル ID を手動で入力してください。',
  ],
  '返回格式不兼容，请使用支持 Chat Completions 的模型服务': [
    'Incompatible response format. Use a model service supporting Chat Completions.',
    '응답 형식이 호환되지 않습니다. Chat Completions를 지원하는 모델 서비스를 사용하세요.',
    '応答形式に互換性がありません。Chat Completions 対応のモデルサービスを使用してください。',
  ],
  '模型未返回可用文本，请检查模型 ID 和接口格式': [
    'Model returned no usable text. Check the model ID and API format.',
    '모델이 유효한 텍스트를 반환하지 않았습니다. 모델 ID 및 API 형식을 확인하세요.',
    '有効なテキストが返されませんでした。モデル ID と API 形式を確認してください。',
  ],
  '语言模型未返回可用结果，请检查服务端模型配置或切换至本地助手': [
    'Model returned no usable result. Check the server configuration or switch to the local assistant.',
    '모델이 유효한 결과를 반환하지 않았습니다. 서버 설정을 확인하거나 로컬 도우미로 전환하세요.',
    '有効な応答がありません。サーバーのモデル設定を確認するか、ローカルアシスタントに切り替えてください。',
  ],
  '请输入 1 到 1500 个字符': [
    'Enter 1 to 1,500 characters.',
    '1~1,500자로 입력하세요.',
    '1～1,500文字で入力してください。',
  ],
  缺少策略上下文: [
    'Missing strategy context.',
    '전략 정보가 누락되었습니다.',
    '戦略の情報が不足しています。',
  ],
  '未安装本地模型，请运行 python -m studio.setup_ai 或配置模型服务': [
    'Local model missing. Run python -m studio.setup_ai or configure a model service.',
    '로컬 모델이 없습니다. python -m studio.setup_ai를 실행하거나 모델 서비스를 설정하세요.',
    'ローカルモデルが未インストールです。python -m studio.setup_ai を実行するか、モデルサービスを設定してください。',
  ],

  // Report summaries and progress
  '《{0}》组合 #{1}，{2}共 {3} 个结算日。': [
    '“{0}” · Set #{1} · {2}{3} settlement day{3:s}.',
    '‘{0}’ 조합 #{1} · {2}결제일 {3}일.',
    '「{0}」組み合わせ #{1}、{2}決済日数は{3}日です。',
  ],
  '{0} 至 {1}，': ['{0} to {1} · ', '{0} ~ {1} · ', '{0} ～ {1}、'],
  '平均 IC 为 {0}，Rank IC 为 {1}，ICIR 为 {2}，IC 胜率为 {3}。IC 衡量因子分数与下一期收益的截面相关性，Rank IC 比较排序。建议按年份检查方向是否一致。':
    [
      'Mean IC {0}, Rank IC {1}, ICIR {2}, IC hit rate {3}. IC measures the cross-sectional correlation between factor scores and next-period returns. Rank IC compares their ranks. Check whether the direction is consistent across years.',
      '평균 IC {0}, Rank IC {1}, ICIR {2}, IC 승률 {3}입니다. IC는 팩터 점수와 다음 기간 수익률 간의 횡단면 상관관계이며 Rank IC는 순위를 비교합니다. 연도별로 방향이 일관되는지 확인하세요.',
      '平均 IC は {0}、Rank IC は {1}、ICIR は {2}、IC 勝率は {3} です。IC はファクタースコアと次期リターンの横断面相関を測り、Rank IC は順位を比較します。年別に方向が一致するか確認してください。',
    ],
  '当前报告没有有效的{0}，请检查区间和因子输出。': [
    'This report has no valid value for {0}. Check the dates and factor output.',
    '이 보고서에 유효한 {0} 값이 없습니다. 기간과 팩터 출력을 확인하세요.',
    'このレポートには有効な{0}がありません。期間とファクターの出力を確認してください。',
  ],
  '{0}按{1}排序，组合 #{2} 排在首位，{3}为 {4}。{5}': [
    '{0}Set #{2} ranks first by {1}. Its {3} is {4}. {5}',
    '{0}{1} 기준으로 조합 #{2}이(가) 1위입니다. {3} 값은 {4}입니다. {5}',
    '{0}{1}で並べると、組み合わせ #{2} が首位です。{3}は {4} です。{5}',
  ],
  '这是样本内筛选结果，建议另选未参与筛选的时段复测。': [
    'This is an in-sample result. Test it again on a period excluded from selection.',
    '표본 내 선별 결과입니다. 선별에 사용하지 않은 기간으로 다시 테스트하세요.',
    'これはサンプル内の選定結果です。選定に使用していない期間で再検証してください。',
  ],
  '累计收益 {0}，同期等权基准 {1}。年化收益 {2}，夏普比率 {3}。': [
    'Cumulative return {0} vs. {1} for the equal-weight benchmark. Annualized return {2}, Sharpe ratio {3}.',
    '누적 수익률 {0}, 동일 기간 동일 가중 벤치마크 {1}. 연환산 수익률 {2}, 샤프 지수 {3}.',
    '累積収益率は {0}、同期間の等ウェイトベンチマークは {1} です。年率リターンは {2}、シャープレシオは {3} です。',
  ],
  '累计收益 {0}。年化收益 {1}，夏普比率 {2}。': [
    'Cumulative return {0}. Annualized return {1}, Sharpe ratio {2}.',
    '누적 수익률 {0}. 연환산 수익률 {1}, 샤프 지수 {2}.',
    '累積収益率は {0} です。年率リターンは {1}、シャープレシオは {2} です。',
  ],
  '最大回撤 {0}，从 {1} 到 {2}。日均双边换手 {3}。可提高费率做敏感性测试，检查收益对成本的依赖。': [
    'Maximum drawdown {0}, from {1} to {2}. Average daily two-way turnover {3}. Raise fees in a sensitivity test to check how much costs affect returns.',
    '최대 낙폭은 {0}이며 기간은 {1}부터 {2}까지입니다. 일평균 양방향 회전율은 {3}입니다. 수수료를 높여 민감도 테스트를 하면 비용이 수익률에 미치는 영향을 확인할 수 있습니다.',
    '最大下落率は {0} で、期間は {1} から {2} です。日次平均の往復回転率は {3} です。手数料を引き上げて感度をテストし、コストがリターンに与える影響を確認できます。',
  ],
  '{0} GPU {1} · {2}': ['{0} GPU {1} · {2}', '{0} GPU {1} · {2}', '{0} GPU {1} · {2}'],
} as const satisfies Record<string, readonly [en: string, ko: string, ja: string]>
