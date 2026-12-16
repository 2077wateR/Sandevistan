import { syncMessages } from './syncMessages.ts'
// The browser and the controller share these status and validation messages.
export const streamMessages = {
  ...syncMessages,
  智能多卡: ['Adaptive', '스마트 분배', '自動分配'],
  强制多卡: ['All GPUs', '모두 사용', '全 GPU 使用'],
  '共 {0} 份任务，按首批实测速度动态分配': [
    'Distribute {0} runs by speed measured from the first batches',
    '첫 배치 속도를 측정해 작업 {0}개를 동적으로 분배합니다',
    '初回バッチの実測速度に応じて {0} 件を動的に分配します',
  ],
  '全部选中显卡共同完成 {0} 份任务': [
    'All selected GPUs share {0} runs',
    '선택한 모든 GPU가 작업 {0}개를 나누어 처리합니다',
    '選択した全 GPU で {0} 件を分担します',
  ],
  '每张卡先跑最多 8 组，结果计入回测。按实测速度分配后续任务，收尾时慢卡可提前停止领取。': [
    'Each GPU starts with up to 8 runs that count toward the results. Measured speeds guide later batches. Slower GPUs may stop taking work near the end.',
    '각 GPU가 최대 8개 조합을 먼저 처리해 결과에 포함합니다. 이후 측정된 속도에 따라 작업을 분배하며 종료가 가까워지면 느린 GPU에는 새 작업을 보내지 않을 수 있습니다.',
    '各 GPU が最初に最大 8 件を処理し、結果に含めます。以後は実測速度で分配し、終盤は遅い GPU への新規割り当てを停止する場合があります。',
  ],
  '全部选中显卡按实测速度持续领取任务，直到任务分完。首批结果计入回测。': [
    'All selected GPUs keep taking batches at their measured speeds until the queue is empty. The first batch counts toward the results.',
    '모든 작업이 분배될 때까지 선택한 모든 GPU가 측정된 속도에 따라 작업을 받습니다. 첫 배치도 결과에 포함됩니다.',
    '未割り当ての作業がなくなるまで、選択した全 GPU に実測速度に応じて分配します。初回の処理も結果に含めます。',
  ],
  '按实测速度分配，收尾时减少慢卡任务': [
    'Uses measured speeds and reduces work on slower GPUs near the end',
    '실측 속도에 따라 분배하고 종료 단계에서 느린 GPU의 작업을 줄입니다',
    '実測速度で分配し、終盤は遅い GPU の割り当てを減らします',
  ],
  全部显卡持续领取任务: [
    'All GPUs take work until the queue is empty',
    '모든 GPU가 작업 소진 시까지 계속 처리합니다',
    '未割り当ての作業がなくなるまで全 GPU に分配します',
  ],
  '已测速 {0}/{1} 张': ['{0}/{1} GPUs measured', 'GPU {0}/{1}개 측정 완료', '{0}/{1} 台の速度を測定済み'],
  '首批实测中 · {0} 组': [
    'Timing first batch · {0} run{0:s}',
    '첫 배치 측정 중 · {0}개',
    '初回計測中 · {0} 件',
  ],
  '首批 {0} 组 · {1} s': ['First batch · {0} run{0:s} in {1} s', '첫 {0}개 · {1}초', '初回 {0} 件 · {1} 秒'],
  '启动 {0} s': ['Startup {0} s', '시작 {0}초', '起動 {0} 秒'],
  '显存复用少传 {0}': [
    'VRAM reuse saved {0} in uploads',
    'VRAM 재사용으로 업로드 {0} 절약',
    'VRAM 再利用で転送を {0} 削減',
  ],
  '{0} 组/秒': ['{0} runs/s', '초당 {0}개', '{0} 件/秒'],
  已停止派发: ['No new batches', '새 작업 중지', '新規割り当て停止'],
  '结果分批保存，可暂停续算。每组完整曲线都会占用本机磁盘空间。': [
    'Results are saved in batches. You can pause and resume. Full curves for every set use local disk space.',
    '결과는 일괄 저장되며 일시 중지 후 재개할 수 있습니다. 각 조합의 전체 곡선은 로컬 디스크에 저장됩니다.',
    '結果はバッチごとに保存され、一時停止と再開ができます。全組み合わせの曲線をローカルディスクに保存します。',
  ],
  已暂停: ['Paused', '일시 중지됨', '一時停止中'],
  暂停回测: ['Pause backtest', '백테스트 일시 중지', 'バックテストを一時停止'],
  继续回测: ['Resume backtest', '백테스트 재개', 'バックテストを再開'],
  回测进行中: ['Running backtest', '백테스트 진행 중', 'バックテスト実行中'],
  正在保存当前批次: ['Saving current batches', '현재 배치 저장 중', '現在のバッチを保存中'],
  '已保存 {0} / {1} 次': ['Saved {0} of {1} tests', '{1}개 중 {0}개 저장됨', '{1} 件中 {0} 件を保存済み'],
  排名随保存进度更新: [
    'Rankings update as results are saved',
    '저장된 결과에 따라 순위가 갱신됩니다',
    '結果の保存に合わせて順位を更新します',
  ],
  继续时只计算剩余组合: [
    'Resume runs only the remaining tests',
    '재개 시 남은 조합만 계산합니다',
    '再開時は残りの組み合わせのみ計算します',
  ],
  恢复断点配置: ['Restore saved settings', '저장된 설정 복원', '保存時の設定を復元'],
  组合编号: ['Set number', '조합 번호', '組み合わせ番号'],
  正在加载曲线: ['Loading chart', '차트 불러오는 중', 'チャートを読み込み中'],
  此时段暂无已保存结果: [
    'No results saved for this period yet',
    '이 기간에 저장된 결과가 없습니다',
    'この期間にはまだ保存結果がありません',
  ],
  '首批保存后即可查看排名与曲线。': [
    'Rankings and charts appear after the first batch is saved.',
    '첫 배치를 저장한 후 순위와 차트를 볼 수 있습니다.',
    '最初のバッチを保存すると順位とチャートを表示します。',
  ],
  '单个参数最多支持 {0} 个取值': [
    'Each parameter accepts up to {0} values.',
    '매개변수별로 최대 {0}개 값을 지원합니다.',
    '各パラメータに最大 {0} 個の値を設定できます。',
  ],
  '热图分区 {0} / {1}': ['Heatmap section {0} of {1}', '히트맵 구역 {0} / {1}', 'ヒートマップ区画 {0} / {1}'],
  请在回测完成后导出全量网格: [
    'Export the full grid once the backtest finishes.',
    '백테스트 완료 후 전체 그리드를 내보내세요.',
    'バックテスト完了後に全件をエクスポートできます。',
  ],
  正在分批保存回测结果: ['Saving results in batches', '배치별로 결과 저장 중', '結果をバッチごとに保存中'],
  '回测已暂停，进度已保存': [
    'Backtest paused. Progress saved.',
    '백테스트를 일시 중지하고 진행 상황을 저장했습니다.',
    'バックテストを一時停止し、進捗を保存しました。',
  ],
  '回测长时间没有进度，已保留断点': [
    'Backtest timed out. Saved progress was kept.',
    '시간이 초과되었습니다. 진행 상황은 보존됩니다.',
    '進捗がないため停止しました。保存結果は維持されます。',
  ],
  该任务不支持暂停: [
    'This task cannot be paused.',
    '이 작업은 일시 중지할 수 없습니다.',
    'このタスクは一時停止できません。',
  ],
  '断点与当前策略不一致，请恢复原配置': [
    'Restore the original settings before resuming.',
    '재개하려면 원래 설정을 복원하세요.',
    '元の設定を復元してから再開してください。',
  ],
  '任务进行中，请先暂停或取消': [
    'Pause or cancel this task first.',
    '먼저 작업을 일시 중지하거나 취소하세요.',
    '先にタスクを一時停止またはキャンセルしてください。',
  ],
  断点记录不完整: [
    'The saved checkpoint is incomplete.',
    '저장된 체크포인트가 불완전합니다.',
    '保存されたチェックポイントが不完全です。',
  ],
  '各显卡或断点使用的行情不一致，请核对数据集': [
    'Market data differs between GPUs or from the checkpoint. Check the dataset.',
    'GPU 또는 체크포인트의 시세가 다릅니다. 데이터셋을 확인하세요.',
    'GPU 間または保存時と相場データが異なります。データセットを確認してください。',
  ],
  该组合在此时段尚未完成: [
    'This set is still pending for this period.',
    '이 기간의 해당 조합은 아직 완료되지 않았습니다.',
    'この期間の組み合わせは未完了です。',
  ],
  回测结果索引无效: [
    'Invalid result index.',
    '결과 인덱스가 잘못되었습니다.',
    '結果のインデックスが無効です。',
  ],
  分页或排序参数无效: [
    'Invalid page or sort order.',
    '페이지 또는 정렬 순서가 잘못되었습니다.',
    'ページまたは並べ替え順が無効です。',
  ],
  筛选条件无效: ['Invalid filter.', '필터가 잘못되었습니다.', 'フィルターが無効です。'],
} as const
