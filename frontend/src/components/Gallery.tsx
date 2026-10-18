import { useRef, useState } from 'react'
import { Film, Trash2, Info, ArrowUpCircle, Loader2, LayoutGrid, GalleryHorizontal } from 'lucide-react'
import type { OutputItem } from '../types'

type Layout = 'strip' | 'grid'
const LAYOUT_KEY = 'gallery.layout'

function readLayout(): Layout {
  try { return localStorage.getItem(LAYOUT_KEY) === 'grid' ? 'grid' : 'strip' } catch { return 'strip' }
}

interface Props {
  outputs:          OutputItem[]
  onSelect:         (item: OutputItem, opts: { direct: boolean }) => void | Promise<void>
  onDelete:         (filename: string) => void | Promise<unknown>
  upscaleModelPath?: string
  onUpscale?:        (item: OutputItem) => void
  upscalingItem?:    string | null   // url of item currently being upscaled
}

export default function Gallery({ outputs, onSelect, onDelete, upscaleModelPath, onUpscale, upscalingItem }: Props) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const [imgDims, setImgDims] = useState<Record<string, { w: number; h: number }>>({})
  const [showInfo, setShowInfo] = useState<string | null>(null)   // url of item with visible info tooltip
  const [layout, setLayout] = useState<Layout>(readLayout)
  const isGrid = layout === 'grid'

  function toggleLayout() {
    const next: Layout = isGrid ? 'strip' : 'grid'
    setLayout(next)
    try { localStorage.setItem(LAYOUT_KEY, next) } catch { /* storage unavailable */ }
  }

  // Strip: the wheel scrolls sideways. Grid: native vertical scroll.
  function handleWheel(e: React.WheelEvent) {
    if (isGrid || !scrollRef.current) return
    e.preventDefault()
    scrollRef.current.scrollLeft += e.deltaY + e.deltaX
  }

  if (outputs.length === 0) return null

  return (
    <div className="relative h-full border-t border-border bg-surface">
      <button
        onClick={toggleLayout}
        aria-label={isGrid ? 'Switch gallery to horizontal strip' : 'Switch gallery to vertical grid'}
        aria-pressed={isGrid}
        className="absolute top-2 right-2 z-30 p-1.5 rounded bg-card border border-border text-muted
                   hover:text-white hover:border-accent transition-colors"
      >
        {isGrid ? <GalleryHorizontal size={14} aria-hidden="true" /> : <LayoutGrid size={14} aria-hidden="true" />}
      </button>
      <div
        ref={scrollRef}
        onWheel={handleWheel}
        className={`h-full pl-4 pr-12 pt-2 ${isGrid ? 'overflow-y-auto overflow-x-hidden' : 'overflow-x-auto overflow-y-hidden'}`}
        style={{ paddingBottom: 'max(8px, env(safe-area-inset-bottom))' }}
      >
        <div className={isGrid
          ? 'grid gap-2 grid-cols-[repeat(auto-fill,minmax(140px,1fr))]'
          : 'flex gap-2 h-full items-center'}>
          {outputs.map((item) => (
            <div
              key={item.url}
              draggable={item.kind !== 'video'}
              onDragStart={e => {
                e.dataTransfer.setData('text/plain', item.url)
                e.dataTransfer.effectAllowed = 'copy'
              }}
              onClick={e => { setShowInfo(null); onSelect(item, { direct: e.metaKey || e.ctrlKey }) }}
              role="button"
              tabIndex={0}
              onKeyDown={e => { if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) onSelect(item, { direct: false }) }}
              aria-label={item.prompt ? item.prompt.slice(0, 120) : (item.name || 'Generated image')}
              className={`relative aspect-square rounded-lg overflow-hidden border border-border
                         hover:border-accent transition-colors group cursor-grab active:cursor-grabbing
                         ${isGrid ? 'w-full bg-bg' : 'shrink-0 h-full'}`}
            >
              {item.kind === 'video' ? (
                <div className="relative w-full h-full bg-card flex items-center justify-center">
                  {/* #t=0.1 makes the browser decode and show a frame instead of a black box */}
                  <video
                    src={`${item.url}#t=0.1`}
                    preload="metadata"
                    muted
                    playsInline
                    draggable={false}
                    aria-hidden="true"
                    className={`w-full h-full ${isGrid ? 'object-contain' : 'object-cover'} hover:opacity-80 transition-opacity pointer-events-none`}
                  />
                  <Film size={14} aria-hidden="true" className="absolute bottom-1.5 left-1.5 text-white/80 drop-shadow" />
                </div>
              ) : (
                <img
                  src={item.url}
                  alt={item.prompt ? item.prompt.slice(0, 120) : (item.name || 'Generated image')}
                  className={`w-full h-full ${isGrid ? 'object-contain' : 'object-cover'} hover:opacity-80 transition-opacity`}
                  draggable={false}
                  onLoad={e => {
                    const img = e.currentTarget
                    setImgDims(prev => ({ ...prev, [item.url]: { w: img.naturalWidth, h: img.naturalHeight } }))
                  }}
                />
              )}

              {/* Action buttons row — top-right */}
              <div className="absolute top-1.5 right-1.5 flex gap-2 opacity-0 group-hover:opacity-100 transition-all z-10">
                {/* Info button */}
                {item.kind !== 'video' && (
                  <button
                    onClick={e => { e.stopPropagation(); setShowInfo(prev => prev === item.url ? null : item.url) }}
                    aria-label="Image dimensions"
                    className="bg-black/70 hover:bg-blue-600 rounded-full p-1.5 transition-colors"
                  >
                    <Info size={16} aria-hidden="true" />
                  </button>
                )}

                {/* Upscale button */}
                {onUpscale && (
                  <button
                    onClick={e => {
                      e.stopPropagation()
                      if (!upscaleModelPath) { alert('Load an upscale model in the Upscale section first.'); return }
                      onUpscale(item)
                    }}
                    aria-label={item.kind === 'video' ? 'Upscale video ×2' : 'Upscale image'}
                    disabled={upscalingItem === item.url}
                    className="bg-black/70 hover:bg-accent rounded-full p-1.5 transition-colors disabled:opacity-60"
                  >
                    {upscalingItem === item.url
                      ? <Loader2 size={16} className="animate-spin" aria-hidden="true" />
                      : <ArrowUpCircle size={16} aria-hidden="true" />
                    }
                  </button>
                )}

                {/* Delete button */}
                <button
                  onClick={e => { e.stopPropagation(); onDelete(item.name) }}
                  aria-label="Delete image"
                  className="bg-black/70 hover:bg-red-600 rounded-full p-1.5 transition-colors"
                >
                  <Trash2 size={16} aria-hidden="true" />
                </button>
              </div>

              {/* Dimensions overlay — shown inside the thumbnail to avoid overflow-hidden clipping */}
              {showInfo === item.url && item.kind !== 'video' && (
                <div
                  onClick={e => e.stopPropagation()}
                  className="absolute inset-0 flex items-center justify-center bg-black/60 z-20 pointer-events-none"
                >
                  <span className="bg-black/90 text-white text-xs font-mono px-2 py-1 rounded border border-white/20">
                    {imgDims[item.url]
                      ? `${imgDims[item.url].w} × ${imgDims[item.url].h} px`
                      : 'Loading…'
                    }
                  </span>
                </div>
              )}

              {/* Prompt tooltip strip on hover */}
              {item.prompt && (
                <div className="absolute inset-x-0 bottom-0 bg-black/75 text-[8px] text-white px-1 py-0.5
                                truncate opacity-0 group-hover:opacity-100 transition-opacity leading-tight">
                  {item.prompt}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
