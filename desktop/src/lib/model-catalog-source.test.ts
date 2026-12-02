import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fetch } from '@tauri-apps/plugin-http'
import { bundledCatalog, fetchCatalog } from './model-catalog-source'

vi.mock('@tauri-apps/plugin-http', () => ({ fetch: vi.fn() }))

const gigaamId = 'gigaam-v4-e2e-rnnt'
const upstreamModel = bundledCatalog.models.find((model) => model.id === 'whisper-tiny')!

function serve(models: unknown[], defaults: Record<string, string> = {}) {
	vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify({ models, defaults })))
}

beforeEach(() => vi.clearAllMocks())

describe('the GigaAM build catalog', () => {
	it('keeps the verified local model when the live catalog does not know it yet', async () => {
		serve([upstreamModel], { '*': upstreamModel.id })
		const catalog = (await fetchCatalog())!
		expect(catalog.models.map((model) => model.id)).toEqual([upstreamModel.id, gigaamId])
		expect(catalog.models[1]).toEqual(bundledCatalog.models.find((model) => model.id === gigaamId))
		expect(catalog.defaults).toEqual({ '*': upstreamModel.id })
		// Other entries removed from upstream stay removed.
		expect(catalog.models.some((model) => model.id === 'whisper-large-v3-turbo')).toBe(false)
	})

	it('uses a published GigaAM entry once available without duplicating it', async () => {
		const published = { ...bundledCatalog.models.find((model) => model.id === gigaamId)!, name: 'Published GigaAM' }
		serve([upstreamModel, published])
		const catalog = (await fetchCatalog())!
		expect(catalog.models.filter((model) => model.id === gigaamId)).toHaveLength(1)
		expect(catalog.models.find((model) => model.id === gigaamId)?.name).toBe('Published GigaAM')
	})

	it('keeps the offline fallback on an unusable live catalog', async () => {
		serve([])
		expect(await fetchCatalog()).toBeNull()
		vi.mocked(fetch).mockResolvedValue(new Response('', { status: 503 }))
		expect(await fetchCatalog()).toBeNull()
	})

	it('pins the downloadable artifact and leaves onboarding defaults unchanged', () => {
		const model = bundledCatalog.models.find((model) => model.id === gigaamId)!
		expect(model.languages).toEqual(['ru', 'en'])
		expect(model.size).toBe(255076352)
		expect(model.sha256).toBe('debd6179b9948beba5c60c0944285e577f732610dd50dee1233884e4b46e3e29')
		expect(Object.values(bundledCatalog.defaults)).not.toContain(gigaamId)
	})
})
