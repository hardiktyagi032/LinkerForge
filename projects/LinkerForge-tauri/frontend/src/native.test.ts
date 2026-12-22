import { describe, expect, it } from 'vitest'
import { getDesktopRuntimeStatus, isDesktopRuntime } from './native'

describe('desktop bridge', () => {
  it('fails closed to browser-preview mode outside Tauri', async () => {
    expect(isDesktopRuntime()).toBe(false)
    await expect(getDesktopRuntimeStatus()).resolves.toMatchObject({
      desktop: false,
      gpuAvailable: false,
      colabfoldAvailable: false,
    })
  })
})

