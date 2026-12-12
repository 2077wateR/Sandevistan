// Set the palette before the first paint, including when the OS uses light mode.
;(() => {
  let preference = 'dark'
  try {
    const saved = localStorage.getItem('sdv-theme')
    if (saved === 'light' || saved === 'system') preference = saved
  } catch {
    // Browsing with storage blocked still supports changing the theme in this tab.
  }
  document.documentElement.dataset.preference = preference
  document.documentElement.dataset.theme =
    preference === 'system'
      ? matchMedia('(prefers-color-scheme: dark)').matches
        ? 'dark'
        : 'light'
      : preference
  if (document.documentElement.dataset.theme === 'light') {
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', '#ffffff')
  }
})()
