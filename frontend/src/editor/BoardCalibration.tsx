import { useRef } from 'react'

const clamp = (n: number) => Math.max(0, Math.min(1, n))
const labels = ['起始品丝一弦', '结束品丝一弦', '结束品丝六弦', '起始品丝六弦']

export function BoardCalibration({
  src,
  points,
  onChange,
}: {
  src: string
  points: number[][]
  onChange: (points: number[][]) => void
}) {
  const surface = useRef<HTMLDivElement>(null)
  function move(index: number, x: number, y: number) {
    onChange(points.map((p, i) => (i === index ? [clamp(x), clamp(y)] : p)))
  }
  return (
    <div
      ref={surface}
      className="calibration"
      onClick={(e) => {
        if (points.length === 4) return
        const rect = e.currentTarget.getBoundingClientRect()
        onChange([
          ...points,
          [
            clamp((e.clientX - rect.left) / rect.width),
            clamp((e.clientY - rect.top) / rect.height),
          ],
        ])
      }}
    >
      <img src={src} alt="选择指板四角" draggable={false} />
      {points.length > 1 && (
        <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
          <polyline
            points={[...points, ...(points.length === 4 ? [points[0]] : [])]
              .map((p) => p.join(','))
              .join(' ')}
            fill={points.length === 4 ? '#52e3b61a' : 'none'}
            stroke="var(--mint)"
            strokeWidth={1.5}
            vectorEffect="non-scaling-stroke"
          />
        </svg>
      )}
      {points.map(([x, y], i) => (
        <button
          type="button"
          aria-label={labels[i]}
          title={labels[i] + ' · 拖动或用方向键微调'}
          key={i}
          style={{ left: x * 100 + '%', top: y * 100 + '%' }}
          onClick={(e) => e.stopPropagation()}
          onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
          onPointerMove={(e) => {
            if (!e.currentTarget.hasPointerCapture(e.pointerId)) return
            const box = surface.current!.getBoundingClientRect()
            move(i, (e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height)
          }}
          onKeyDown={(e) => {
            const arrows: Record<string, number[]> = {
              ArrowLeft: [-1, 0],
              ArrowRight: [1, 0],
              ArrowUp: [0, -1],
              ArrowDown: [0, 1],
            }
            const delta = arrows[e.key]
            if (!delta) return
            e.preventDefault()
            e.stopPropagation()
            const box = surface.current!.getBoundingClientRect()
            move(i, x + delta[0] / box.width, y + delta[1] / box.height)
          }}
        >
          {i + 1}
        </button>
      ))}
    </div>
  )
}
