export function getStorage<T>(key: string, initial: T) {
  try {
    return (JSON.parse(localStorage.getItem(key) ?? 'null') as T) ?? initial
  } catch {
    return initial
  }
}

export function setStorage(key: string, data: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(data))
    return true
  } catch {
    return false
  }
}
