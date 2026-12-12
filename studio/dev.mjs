import { createServer } from 'vite'
import { launch } from './launch.mjs'

launch('studio', ['--dev', '--port', '8797'])
const vite = await createServer()
await vite.listen()
vite.printUrls()
