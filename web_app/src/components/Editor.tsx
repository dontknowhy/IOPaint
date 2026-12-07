import {
  SyntheticEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
} from "react"
import { useToast } from "@/components/ui/use-toast"
import {
  ReactZoomPanPinchContentRef,
  TransformComponent,
  TransformWrapper,
} from "react-zoom-pan-pinch"
import { useKeyPressEvent } from "react-use"
import { exportImage, runPlugin, saveBlobToOutput } from "@/lib/api"
import { IconButton } from "@/components/ui/button"
import {
  askWritePermission,
  buildDownloadName,
  cn,
  copyCanvasImage,
  canvasToBlob,
  downloadImage,
  drawLineWithinRect,
  drawLines,
  fitCanvasBitmap,
  generateMask,
  getErrorMessage,
  isMidClick,
  isRightClick,
  mouseXY,
  strokeBounds,
  srcToFile,
  touchPointXY,
} from "@/lib/utils"
import { Eraser, Eye, Redo, Undo, Expand, Download } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useDisplayImage } from "@/hooks/useImage"
import { Slider } from "./ui/slider"
import { DisplayImage, Line, PluginName, Point } from "@/lib/types"
import { decideTouchGesture, lastTouchPoint } from "@/lib/touchGesture"
import {
  editSessionExpiredError,
  getRenderRevision,
  useStore,
} from "@/lib/states"
import Cropper from "./Cropper"
import { InteractiveSegPoints } from "./InteractiveSeg"
import useHotKey from "@/hooks/useHotkey"
import Extender from "./Extender"
import {
  IMAGE_CANVAS_MAX_PIXELS,
  MASK_CANVAS_MAX_PIXELS,
  MAX_BRUSH_SIZE,
  MIN_BRUSH_SIZE,
  SHORTCUT_KEY_CHANGE_BRUSH_SIZE,
} from "@/lib/const"

const TOOLBAR_HEIGHT = 200
const COMPARE_SLIDER_DURATION_MS = 300
// 触控板捏合 / Ctrl+滚轮的恒定缩放速度：每单位 deltaY 缩放固定倍数
// （指数缩放，几何级数，任何缩放级别下手感一致）
const WHEEL_ZOOM_SPEED = 0.003
// Page Up / Page Down 键盘缩放的每次缩放倍数
const KEY_ZOOM_FACTOR = 1.25
const MAX_SCALE = 50
// 双指中判定“哪根手指在动”的移动阈值（px）
const TOUCH_MOVE_THRESHOLD = 10
// 判定“哪根手指按住了没动”的阈值（px），避免把捏合开始阶段误判成锚定绘制
const TOUCH_ANCHOR_THRESHOLD = 6
// 判定「一指定住、另一指拖动」需要连续保持的时长（ms）：捏合的第一帧
// 常常只有一根手指先动，立刻起笔会在扩散模型上误触发一次昂贵的 inpaint
const TOUCH_DRAW_DWELL_MS = 120
// 单指落笔前的等待（ms）：触屏上「画一笔」和「捏合缩放」都从一根手指开始，
// 先等这么久再起笔——第二根手指在这期间落下就当作缩放，一笔都不留。
// 只影响 touch 事件（手指），鼠标/触控笔的 pointer 路径不受影响。
const TOUCH_DRAW_START_DELAY_MS = 80
interface EditorProps {
  file: File
}

// 原生 touch 监听器需要的最新状态/函数快照
type TouchLatestState = {
  context?: CanvasRenderingContext2D
  isProcessing: boolean
  isPanning: boolean
  isInpainting: boolean
  isDraging: boolean
  isOriginalLoaded: boolean
  brushSize: number
  runMannually: boolean
  originalSrc: string
  isInteractiveSeg: boolean
  clicks: number[][]
  startStroke: (pt: Point) => void
  pushStrokePoint: (pt: Point) => void
  commitCurrentStroke: () => void
  cancelCurrentStroke: () => void
  runInteractiveSeg: (clicks: number[][]) => void
  runInpainting: () => Promise<void>
  updateInteractiveSegState: (state: { clicks: number[][] }) => void
  setIsDraging: (value: boolean) => void
  // 结束当前笔画（画布外松开鼠标时也走这条路径）
  finishStroke: () => void
}

export default function Editor(props: EditorProps) {
  const { file } = props
  const { toast } = useToast()
  const { t } = useTranslation()

  const [
    disableShortCuts,
    windowSize,
    isInpainting,
    imageWidth,
    imageHeight,
    showCropper,
    showExtender,
    enableManualInpainting,
    modelType,
    enableDownloadMask,
    enableAutoSaving,
    setImageSize,
    setBaseBrushSize,
    getCurrentTargetFile,
    interactiveSegState,
    updateInteractiveSegState,
    commitStroke,
    undo,
    redo,
    undoDisabled,
    redoDisabled,
    isProcessing,
    updateAppState,
    runMannually,
    runInpainting,
    isCropperExtenderResizing,
    decreaseBaseBrushSize,
    increaseBaseBrushSize,
  ] = useStore((state) => [
    state.disableShortCuts,
    state.windowSize,
    state.isInpainting,
    state.imageWidth,
    state.imageHeight,
    // 只订阅 Editor 真正读的那几个 settings 字段，而不是整个 settings 对象：
    // 侧栏滑块/提示词输入每敲一下都会生成新的 settings，订阅整个对象会让
    // Editor（TransformWrapper + 两块画布 + Cropper/Extender）陪着重绘一次。
    state.settings.showCropper,
    state.settings.showExtender,
    state.settings.enableManualInpainting,
    state.settings.model.model_type,
    state.settings.enableDownloadMask,
    state.serverConfig.enableAutoSaving,
    state.setImageSize,
    state.setBaseBrushSize,
    state.getCurrentTargetFile,
    state.interactiveSegState,
    state.updateInteractiveSegState,
    state.commitStroke,
    state.undo,
    state.redo,
    state.undoDisabled(),
    state.redoDisabled(),
    state.getIsProcessing(),
    state.updateAppState,
    state.runMannually(),
    state.runInpainting,
    state.isCropperExtenderResizing,
    state.decreaseBaseBrushSize,
    state.increaseBaseBrushSize,
  ])
  const baseBrushSize = useStore((state) => state.editorState.baseBrushSize)
  const brushSize = useStore((state) => state.getBrushSize())
  const renders = useStore((state) => state.editorState.renders)
  const extraMasks = useStore((state) => state.editorState.extraMasks)
  const temporaryMasks = useStore((state) => state.editorState.temporaryMasks)
  const lineGroups = useStore((state) => state.editorState.lineGroups)
  const curLineGroup = useStore((state) => state.editorState.curLineGroup)

  // Local State
  const [showOriginal, setShowOriginal] = useState(false)
  const [original, isOriginalLoaded] = useDisplayImage(file)
  const [context, setContext] = useState<CanvasRenderingContext2D>()
  const [imageContext, setImageContext] = useState<CanvasRenderingContext2D>()
  const [showBrush, setShowBrush] = useState(false)
  const [showRefBrush, setShowRefBrush] = useState(false)
  const [isPanning, setIsPanning] = useState<boolean>(false)

  const containerRef = useRef<HTMLDivElement>(null)
  const toolbarRef = useRef<HTMLDivElement>(null)
  const originalCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const strokeRef = useRef<Line | null>(null)
  // 当前笔画已经画到第几个点（后面这些点等下一帧再画）
  const strokeDrawnCountRef = useRef(0)
  // 待 flush 的笔画帧 id
  const strokeFrameRef = useRef(0)
  const brushCursorRef = useRef<HTMLDivElement>(null)
  const cursorPosRef = useRef<Point>({ x: -1, y: -1 })
  const cursorFrameRef = useRef<number>(0)
  const timeoutRefs = useRef<Set<ReturnType<typeof setTimeout>>>(new Set())
  const spacePressedRef = useRef(false)

  const trackedTimeout = useCallback((fn: () => void, ms: number) => {
    const id: ReturnType<typeof setTimeout> = setTimeout(() => {
      timeoutRefs.current.delete(id)
      fn()
    }, ms)
    timeoutRefs.current.add(id)
    return id
  }, [])
  // ---- 触屏状态机（原生监听器，绕开 React passive 限制）----
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  // 每根手指上次的屏幕坐标（identifier -> {x,y}）
  const touchPositionsRef = useRef<Map<number, { x: number; y: number }>>(
    new Map()
  )
  // 当前触摸意图：pending=多指刚落下待判断；single=单指绘制；
  // draw=一指定住一指定画（保留触控板/触屏的锚定绘制）；gesture=双指缩放/平移
  const touchModeRef = useRef<"pending" | "single" | "draw" | "gesture" | null>(
    null
  )
  // 正在驱动笔画的指头 identifier
  const drawingTouchIdRef = useRef<number | null>(null)
  // pending 状态下“第一次满足绘制条件”的时间戳（performance.now）
  const touchPendingSinceRef = useRef<number | null>(null)
  // 进入 draw 时锚定指的起点，漂移超过阈值说明其实是捏合
  const touchAnchorStartRef = useRef<{
    id: number
    x: number
    y: number
  } | null>(null)
  // 单指起笔延迟：等待期间先缓存起点与后续点，第二根手指落下就整笔丢弃
  const pendingSingleTouchRef = useRef<{
    id: number
    start: Point
    points: Point[]
    timer: ReturnType<typeof setTimeout> | null
  } | null>(null)
  // 供原生 touch 监听器读取的最新状态与函数
  const latestRef = useRef<TouchLatestState | null>(null)

  const [scale, setScale] = useState<number>(1)
  const [panned, setPanned] = useState<boolean>(false)
  const [minScale, setMinScale] = useState<number>(1.0)
  const windowCenterX = windowSize.width / 2
  const windowCenterY = windowSize.height / 2
  const viewportRef = useRef<ReactZoomPanPinchContentRef | null>(null)
  // Indicates that the image has been loaded and is centered on first load
  const [initialCentered, setInitialCentered] = useState(false)

  const [isDraging, setIsDraging] = useState(false)

  const [sliderPos, setSliderPos] = useState<number>(0)
  const [isChangingBrushSizeByWheel, setIsChangingBrushSizeByWheel] =
    useState<boolean>(false)

  const hadDrawSomething = useCallback(() => {
    return strokeRef.current !== null || curLineGroup.length !== 0
  }, [curLineGroup])

  // 显示用原图/渲染画布的分辨率：不超过 IMAGE_CANVAS_MAX_PIXELS，坐标仍用原图坐标，
  // 靠 ctx.setTransform 映射。位图不小于原图时缩放为 1，与原来完全一致。
  const {
    bitmapWidth: imageCanvasWidth,
    bitmapHeight: imageCanvasHeight,
    scaleX: imageScaleX,
    scaleY: imageScaleY,
  } = useMemo(
    () => fitCanvasBitmap(imageWidth, imageHeight, IMAGE_CANVAS_MAX_PIXELS),
    [imageWidth, imageHeight]
  )

  useEffect(() => {
    if (
      !imageContext ||
      !isOriginalLoaded ||
      imageWidth === 0 ||
      imageHeight === 0
    ) {
      return
    }
    const render = renders.length === 0 ? original : renders[renders.length - 1]
    if (!render) {
      return
    }
    // 位图按上限等比缩小（见 IMAGE_CANVAS_MAX_PIXELS），坐标仍用原图单位。
    // 改 width/height 会清空位图并重置变换，所以之后必须重新 setTransform。
    if (imageContext.canvas.width !== imageCanvasWidth) {
      imageContext.canvas.width = imageCanvasWidth
    }
    if (imageContext.canvas.height !== imageCanvasHeight) {
      imageContext.canvas.height = imageCanvasHeight
    }
    // clearRect / drawImage 分两次设置变换：先在 identity 下清整块位图，
    // 再按位图实际尺寸反算的 scaleX/scaleY 绘制。两个轴各自取整后再反算，
    // 目标矩形正好铺满位图，不会留下未被覆盖的半透明像素行。
    imageContext.setTransform(1, 0, 0, 1, 0, 0)
    imageContext.clearRect(0, 0, imageCanvasWidth, imageCanvasHeight)
    imageContext.setTransform(imageScaleX, 0, 0, imageScaleY, 0, 0)
    imageContext.drawImage(render.bitmap, 0, 0, imageWidth, imageHeight)
  }, [
    renders,
    original,
    isOriginalLoaded,
    imageContext,
    imageHeight,
    imageWidth,
    imageCanvasWidth,
    imageCanvasHeight,
    imageScaleX,
    imageScaleY,
  ])

  // 对比滑块的「原图」直接用 useDisplayImage 解好的显示位图，避免再解一次
  // 全分辨率原图（12/30MP 约 48/120MB）。
  useEffect(() => {
    if (!showOriginal || !original) {
      return
    }
    const canvas = originalCanvasRef.current
    if (!canvas) {
      return
    }
    canvas.width = original.width
    canvas.height = original.height
    canvas.getContext("2d")?.drawImage(original.bitmap, 0, 0)
  }, [showOriginal, original])

  // 显示用掩膜画布的分辨率：不超过 MASK_CANVAS_MAX_PIXELS，坐标仍用原图坐标，
  // 靠 ctx.setTransform 映射。maskScale === 1 时与原来完全一致。
  const maskScale = useMemo(() => {
    if (imageWidth === 0 || imageHeight === 0) {
      return 1
    }
    const pixels = imageWidth * imageHeight
    if (pixels <= MASK_CANVAS_MAX_PIXELS) {
      return 1
    }
    return Math.sqrt(MASK_CANVAS_MAX_PIXELS / pixels)
  }, [imageWidth, imageHeight])
  const maskCanvasWidth = Math.max(1, Math.round(imageWidth * maskScale))
  const maskCanvasHeight = Math.max(1, Math.round(imageHeight * maskScale))
  // 给原生 touch 监听器用的最新快照
  const maskScaleRef = useRef(maskScale)
  maskScaleRef.current = maskScale

  // 给原图分辨率的坐标 -> 画布位图像素 的换算，供绘制路径复用
  const applyMaskTransform = useCallback(
    (ctx: CanvasRenderingContext2D, scale: number) => {
      ctx.setTransform(scale, 0, 0, scale, 0, 0)
    },
    []
  )

  // 已提交内容（已提交的笔迹/掩膜/分割临时掩膜）画在这个“底层”画布上，
  // 显示画布 = 底层画布 + 当前正在画的笔画。
  // 底层画布只在内容真正变化时重建；单纯提交新笔画时只把新增的那一笔补上去。
  const maskBaseCanvasRef = useRef<HTMLCanvasElement | null>(null)
  // 底层画布已经画到 curLineGroup 的第几条（用于增量追加）
  const baseDrawnLinesRef = useRef<Line[]>([])
  // 上一次 redrawMaskCanvas 的“内容类”入参，用来判断能不能只做增量追加
  const baseContentRef = useRef<{
    temporaryMasks: HTMLImageElement[]
    extraMasks: HTMLImageElement[]
    segMask: HTMLImageElement | null
    segClicks: number[][]
    imageWidth: number
    imageHeight: number
    context: CanvasRenderingContext2D | undefined
  } | null>(null)

  const redrawMaskCanvas = useCallback(() => {
    if (
      !context ||
      !isOriginalLoaded ||
      imageWidth === 0 ||
      imageHeight === 0
    ) {
      return
    }
    let base = maskBaseCanvasRef.current
    if (!base) {
      base = document.createElement("canvas")
      maskBaseCanvasRef.current = base
    }
    // 画布位图跟着显示分辨率走，尺寸变化时同步（改 width/height 会清空位图并
    // 重置变换，所以之后必须重新 setTransform）
    const bitmapChanged =
      base.width !== maskCanvasWidth || base.height !== maskCanvasHeight
    if (bitmapChanged) {
      base.width = maskCanvasWidth
      base.height = maskCanvasHeight
      baseDrawnLinesRef.current = []
    }
    const baseCtx = base.getContext("2d")
    if (!baseCtx) {
      return
    }

    const segMask = interactiveSegState.tmpInteractiveSegMask ?? null
    const prev = baseContentRef.current
    // 内容没变、且 curLineGroup 是在已画部分后面追加的 => 只需补画新增的笔画
    const appendable =
      !bitmapChanged &&
      prev !== null &&
      prev.temporaryMasks === temporaryMasks &&
      prev.extraMasks === extraMasks &&
      prev.segMask === segMask &&
      prev.segClicks === interactiveSegState.clicks &&
      prev.imageWidth === imageWidth &&
      prev.imageHeight === imageHeight &&
      prev.context === context &&
      curLineGroup.length >= baseDrawnLinesRef.current.length &&
      baseDrawnLinesRef.current.every(
        (line, i) => curLineGroup[i] === line
      )

    if (appendable) {
      applyMaskTransform(baseCtx, maskScale)
      for (
        let i = baseDrawnLinesRef.current.length;
        i < curLineGroup.length;
        i++
      ) {
        drawLines(baseCtx, [curLineGroup[i]])
      }
      baseDrawnLinesRef.current = curLineGroup.slice()
    } else {
      baseCtx.setTransform(1, 0, 0, 1, 0, 0)
      baseCtx.clearRect(0, 0, base.width, base.height)
      applyMaskTransform(baseCtx, maskScale)
      temporaryMasks.forEach((maskImage) => {
        baseCtx.drawImage(maskImage, 0, 0, imageWidth, imageHeight)
      })
      extraMasks.forEach((maskImage) => {
        baseCtx.drawImage(maskImage, 0, 0, imageWidth, imageHeight)
      })
      if (interactiveSegState.isInteractiveSeg && segMask) {
        baseCtx.drawImage(segMask, 0, 0, imageWidth, imageHeight)
      }
      // 只画当前提交的笔画（curLineGroup）。inpaint 完成后由 runInpainting
      // 清空 curLineGroup，掩膜随之从画布清除（标准行为）。
      drawLines(baseCtx, curLineGroup)
      baseDrawnLinesRef.current = curLineGroup.slice()
    }
    baseContentRef.current = {
      temporaryMasks,
      extraMasks,
      segMask,
      segClicks: interactiveSegState.clicks,
      imageWidth,
      imageHeight,
      context,
    }

    const canvas = context.canvas
    if (canvas.width !== maskCanvasWidth) {
      canvas.width = maskCanvasWidth
    }
    if (canvas.height !== maskCanvasHeight) {
      canvas.height = maskCanvasHeight
    }
    context.setTransform(1, 0, 0, 1, 0, 0)
    context.clearRect(0, 0, maskCanvasWidth, maskCanvasHeight)
    // base 和显示画布位图尺寸相同，这里是 1:1 拷贝，必须在 identity 下做；
    // 缩放变换要等 drawImage 之后再上，否则整块内容会被二次缩小
    context.drawImage(base, 0, 0, maskCanvasWidth, maskCanvasHeight)
    applyMaskTransform(context, maskScale)
    // 把进行中的笔画补上：上面整块重画把它擦掉了，避免绘制过程中出现空白
    if (strokeRef.current) {
      drawLines(context, [strokeRef.current])
      strokeDrawnCountRef.current = strokeRef.current.pts.length
    }
  }, [
    temporaryMasks,
    extraMasks,
    isOriginalLoaded,
    interactiveSegState,
    context,
    curLineGroup,
    imageHeight,
    imageWidth,
    maskCanvasWidth,
    maskCanvasHeight,
    maskScale,
    applyMaskTransform,
  ])

  useEffect(() => {
    redrawMaskCanvas()
  }, [redrawMaskCanvas])

  const hadRunInpainting = () => {
    return renders.length !== 0
  }

  const getCurrentWidthHeight = useCallback(() => {
    let width = 512
    let height = 512
    if (!isOriginalLoaded) {
      return [width, height]
    }
    if (renders.length === 0) {
      width = original?.logicalWidth ?? 512
      height = original?.logicalHeight ?? 512
    } else {
      // 显示位图可能只有 16Mi，坐标/导出必须用逻辑尺寸（响应头 / 图片头）
      width = renders[renders.length - 1].logicalWidth
      height = renders[renders.length - 1].logicalHeight
    }

    return [width, height]
  }, [original, isOriginalLoaded, renders])

  // Draw once the original image is loaded
  useEffect(() => {
    if (!isOriginalLoaded) {
      return
    }

    const [width, height] = getCurrentWidthHeight()
    if (width !== imageWidth || height !== imageHeight) {
      setImageSize(width, height)
    }

    const rW = windowSize.width / width
    const rH = (windowSize.height - TOOLBAR_HEIGHT) / height

    let s = 1.0
    if (rW < 1 || rH < 1) {
      s = Math.min(rW, rH)
    }
    setMinScale(s)
    setScale(s)

    if (context?.canvas) {
      // 位图尺寸用显示分辨率；redrawMaskCanvas 会随后重置变换并重建内容
      if (maskCanvasWidth != context.canvas.width) {
        context.canvas.width = maskCanvasWidth
      }
      if (maskCanvasHeight != context.canvas.height) {
        context.canvas.height = maskCanvasHeight
      }
    }

    if (!initialCentered) {
      // 防止每次擦除以后图片 zoom 还原
      viewportRef.current?.centerView(s, 1)
      setInitialCentered(true)
    }
  }, [
    viewportRef,
    imageHeight,
    imageWidth,
    original,
    isOriginalLoaded,
    windowSize,
    initialCentered,
    getCurrentWidthHeight,
    context?.canvas,
    setImageSize,
    maskCanvasWidth,
    maskCanvasHeight,
  ])

  useEffect(() => {
    // 尺寸为 0 是 setFile 清空旧尺寸的瞬间（新图还没解码）：此时 centerView
    // 会把旧图重置回 fit 比例，而屏幕上的内容要等新图 onload 才换，看起来就是
    // 换图时先闪一下重置。等 0 → 新尺寸后再居中，顺带覆盖 undo/redo 的尺寸变化。
    if (imageWidth <= 0 || imageHeight <= 0) {
      return
    }
    // render 改变尺寸以后，undo/redo 重新 center
    viewportRef?.current?.centerView(minScale, 1)
  }, [imageHeight, imageWidth, viewportRef, minScale])

  // 用户自己缩放/平移过（panned：zoomAt/panBy/onPanning/onPinching 都置 true，重置按钮置回 false）
  const viewIsDefaultRef = useRef(!panned)
  useEffect(() => {
    viewIsDefaultRef.current = !panned
  }, [panned])

  // 窗口尺寸变化后补一次居中。minScale 没变时上面那个 effect 不会跑（minScale 由高度决定），
  // 视图会停在上次居中时的偏移上：实测 1024² 只拖宽 200px 偏 96px，适配比例被夹在 1 的
  // 256² 小图任何 resize 都偏（宽高同变 30 次偏 152px）。centerView 按 wrapper 的实际尺寸
  // 重算偏移，所以 windowSize 只当触发信号。用户动过视图就不插手。
  useEffect(() => {
    if (!viewIsDefaultRef.current) {
      return
    }
    const viewport = viewportRef?.current
    // animationTime=0：库在 animate() 里对 0 直接 setTransformState（同步），非 0 走 rAF，
    // 会被同一批 commit 里的后续更新取消掉、最后一次居中落不上（实测残差 = 上一步的目标）
    viewport?.centerView(minScale, 0)
  }, [windowSize, minScale, viewportRef])

  // Zoom reset
  const resetZoom = useCallback(() => {
    if (!minScale || !windowSize) {
      return
    }
    const viewport = viewportRef.current
    if (!viewport) {
      return
    }
    const offsetX = (windowSize.width - imageWidth * minScale) / 2
    const offsetY = (windowSize.height - imageHeight * minScale) / 2
    viewport.setTransform(offsetX, offsetY, minScale, 200, "easeOutQuad")
    if (viewport.instance.transformState.scale) {
      viewport.instance.transformState.scale = minScale
    }

    setScale(minScale)
    setPanned(false)
  }, [
    viewportRef,
    windowSize,
    imageHeight,
    imageWidth,
    minScale,
  ])

  const handleEscPressed = () => {
    if (isProcessing) {
      return
    }

    if (isDraging) {
      setIsDraging(false)
    } else {
      resetZoom()
    }
  }

  useHotKey("Escape", handleEscPressed, [
    isDraging,
    isInpainting,
    resetZoom,
    // drawOnCurrentRender,
  ])

  // 画笔游标是否可见：与下面 JSX 的 opacity 用同一个条件，避免两处判断漂移
  const isBrushVisible =
    showBrush &&
    !isInpainting &&
    !isPanning &&
    !interactiveSegState.isInteractiveSeg

  const writeBrushCursor = useCallback((x: number, y: number) => {
    if (brushCursorRef.current) {
      brushCursorRef.current.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`
    }
  }, [])

  const updateCursorPos = (x: number, y: number) => {
    cursorPosRef.current = { x, y }
    // 游标不可见时只记位置：每次 mousemove 都写一次 style 会白白触发样式重算
    if (!isBrushVisible) {
      return
    }
    if (cursorFrameRef.current !== 0) {
      return
    }
    cursorFrameRef.current = requestAnimationFrame(() => {
      cursorFrameRef.current = 0
      const { x: posX, y: posY } = cursorPosRef.current
      writeBrushCursor(posX, posY)
    })
  }

  // 游标从不可见变回可见时补写一次位置：上面早退期间只记了位置没写样式，
  // 不补的话游标会停在上一次可见时的位置，直到下一次移动
  useEffect(() => {
    if (isBrushVisible) {
      writeBrushCursor(cursorPosRef.current.x, cursorPosRef.current.y)
    }
  }, [isBrushVisible, writeBrushCursor])

  useEffect(() => {
    // 同一个 Set 只会增删、不会重新赋值，先取出引用供 cleanup 使用
    const pendingTimeouts = timeoutRefs.current
    return () => {
      if (cursorFrameRef.current !== 0) {
        cancelAnimationFrame(cursorFrameRef.current)
      }
      if (strokeFrameRef.current !== 0) {
        cancelAnimationFrame(strokeFrameRef.current)
      }
      for (const t of pendingTimeouts) {
        clearTimeout(t)
      }
      pendingTimeouts.clear()
    }
  }, [])

  const onMouseMove = (ev: SyntheticEvent) => {
    const mouseEvent = ev.nativeEvent as MouseEvent
    updateCursorPos(mouseEvent.pageX, mouseEvent.pageY)
  }

  const startStroke = (pt: Point) => {
    if (!context?.canvas) {
      return
    }
    strokeDrawnCountRef.current = 0
    strokeRef.current = { size: brushSize, pts: [pt] }
    // 也要 flush 一次，这样“点一下不拖”也能留下一个圆点
    scheduleStrokeFlush()
  }

  // 把当前笔画里“还没画”的新增点画到显示画布上。
  // 只重画新增线段的包围盒（脏矩形）：清掉上一帧画在这里的像素 -> 从底层画布
  // 拷回已提交内容 -> 在同一块区域里重新描一次整条当前笔画。
  // 整条路径在一次 stroke() 内并集覆盖，笔刷的半透明不会自我叠加成实心，
  // 像素结果与“每次全画布重画”完全一致，但每帧的代价只跟笔尖扫过的一小块
  // 区域有关，不再随图片分辨率增长。
  const flushStroke = useCallback(() => {
    strokeFrameRef.current = 0
    const stroke = strokeRef.current
    const ctx = context
    if (!stroke || !ctx) {
      return
    }
    const from = strokeDrawnCountRef.current
    if (from >= stroke.pts.length) {
      return
    }
    const base = maskBaseCanvasRef.current
    if (!base || !ctx.canvas.width || !ctx.canvas.height) {
      return
    }
    const scale = maskScaleRef.current
    // 脏矩形要带上“上一个已画点”：本次新增的第一个线段是 上一点 -> 新点，
    // 只取新点的话，快速甩笔时这段会伸到脏矩形外面，那部分像素就永远补不上
    const added: Line = {
      size: stroke.size,
      pts: stroke.pts.slice(Math.max(0, from - 1)),
    }
    // 圆头笔刷会画到路径外 lineWidth/2（注意 strokeBounds 用的是原图坐标，
    // 这里也要用原图单位；多留 2 个画布像素给抗锯齿和 floor/ceil 取整）
    const pad = (stroke.size ?? brushSize) / 2 + 2 / scale
    const dirty = strokeBounds(added, pad)
    if (!dirty) {
      return
    }
    // 脏矩形换算到画布位图像素，并夹到画布范围内
    const x0 = Math.max(0, Math.floor(dirty.x * scale))
    const y0 = Math.max(0, Math.floor(dirty.y * scale))
    const x1 = Math.min(
      ctx.canvas.width,
      Math.ceil((dirty.x + dirty.w) * scale)
    )
    const y1 = Math.min(
      ctx.canvas.height,
      Math.ceil((dirty.y + dirty.h) * scale)
    )
    const bw = x1 - x0
    const bh = y1 - y0
    if (bw <= 0 || bh <= 0) {
      return
    }
    // clearRect / drawImage / clip 必须用同一个矩形，否则两者之间那圈像素
    // 被清掉又没补描，笔迹上会出现 1px 的缺口
    ctx.save()
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.clearRect(x0, y0, bw, bh)
    ctx.drawImage(base, x0, y0, bw, bh, x0, y0, bw, bh)
    ctx.beginPath()
    ctx.rect(x0, y0, bw, bh)
    ctx.clip()
    applyMaskTransform(ctx, scale)
    // 只描与脏矩形相交的线段（合成一次 stroke，自交处仍只着色一次）：
    // 脏矩形外的线段本来就会被上面的 clip 去掉，略过它们结果逐像素不变，
    // 而每帧的路径长度不再随已画点数增长（原来的 O(n²) 重描）。
    drawLineWithinRect(ctx, stroke, dirty, pad)
    ctx.restore()
    strokeDrawnCountRef.current = stroke.pts.length
  }, [context, brushSize, applyMaskTransform])

  const scheduleStrokeFlush = useCallback(() => {
    if (strokeFrameRef.current !== 0) {
      return
    }
    // 用 rAF 合帧：一次绘制期间可能有上百个 pointermove，
    // 但每个显示帧只需要把最新的一段画上去
    strokeFrameRef.current = requestAnimationFrame(flushStroke)
  }, [flushStroke])

  const cancelStrokeFlush = useCallback(() => {
    if (strokeFrameRef.current !== 0) {
      cancelAnimationFrame(strokeFrameRef.current)
      strokeFrameRef.current = 0
    }
  }, [])

  // 追加一个绘制点：只记录坐标，实际绘制由 rAF 合帧后统一做（见 flushStroke）
  const pushStrokePoint = useCallback(
    (pt: Point) => {
      const stroke = strokeRef.current
      if (!stroke) {
        return
      }
      const last = stroke.pts[stroke.pts.length - 1]
      if (last && last.x === pt.x && last.y === pt.y) {
        return
      }
      stroke.pts.push(pt)
      scheduleStrokeFlush()
    },
    [scheduleStrokeFlush]
  )

  const commitCurrentStroke = () => {
    const stroke = strokeRef.current
    if (!stroke) {
      return
    }
    // 先把这一帧剩下的点画完再提交，避免最后一小段留白
    cancelStrokeFlush()
    flushStroke()
    strokeRef.current = null
    strokeDrawnCountRef.current = 0
    commitStroke(stroke)
  }

  // 取消进行中的笔画：丢弃 strokeRef 并重绘掩膜画布，移除已画上去的临时笔迹
  const cancelCurrentStroke = useCallback(() => {
    if (!strokeRef.current) {
      return
    }
    cancelStrokeFlush()
    strokeRef.current = null
    strokeDrawnCountRef.current = 0
    setIsDraging(false)
    redrawMaskCanvas()
  }, [redrawMaskCanvas, cancelStrokeFlush])

  const onMouseDrag = (ev: SyntheticEvent) => {
    if (isProcessing) {
      return
    }

    if (interactiveSegState.isInteractiveSeg) {
      return
    }
    if (isPanning) {
      return
    }
    if (!isDraging) {
      return
    }
    if (!strokeRef.current) {
      return
    }
    // getCoalescedEvents 带上浏览器合并掉的中间点，快速划动时笔迹不会断
    const nativeEvent = ev.nativeEvent as MouseEvent
    // 鼠标在 header/侧栏上松开时 canvas 收不到 mouseup，window 监听器会兜底
    // 结束笔画；这里再按 buttons 兜一层（比如在浏览器窗口外松开后移回来），
    // 否则回到画布的第一下移动会接着画出不在 mask_strokes 里的 ghost 笔迹。
    if (nativeEvent.buttons === 0) {
      finishStroke()
      return
    }
    const withCoalesced = nativeEvent as MouseEvent & {
      getCoalescedEvents?: () => MouseEvent[]
    }
    if (typeof withCoalesced.getCoalescedEvents === "function") {
      const events = withCoalesced.getCoalescedEvents()
      if (events.length > 1) {
        for (const coalesced of events) {
          const xy = mouseXY(coalesced)
          pushStrokePoint(xy)
        }
        return
      }
    }
    pushStrokePoint(mouseXY(nativeEvent))
  }

  const runInteractiveSeg = async (newClicks: number[][]) => {
    updateAppState({ isPluginRunning: true })
    try {
      // FE-1/D-11：getCurrentTargetFile 也可能 reject，必须放进 try，
      // 否则 isPluginRunning 永远停在 true（编辑器交互被 getIsProcessing 挡死）
      const targetFile = await getCurrentTargetFile()
      // API-1/D-12：clicks 的 schema 类型是 List[List[int]]，pydantic 对小数
      // 坐标直接 422（已实测）。鼠标/触屏/缩放后的坐标可能带小数，
      // 这里在入口统一取整，覆盖所有调用来源；笔迹绘制的浮点精度不受影响。
      const clicks = newClicks.map(([x, y, ...rest]) => [
        Math.round(x),
        Math.round(y),
        ...rest,
      ])
      const res = await runPlugin(
        true,
        PluginName.InteractiveSeg,
        targetFile,
        undefined,
        clicks
      )
      const { blob } = res
      const blobUrl = URL.createObjectURL(blob)
      const img = new Image()
      img.onload = () => {
        URL.revokeObjectURL(blobUrl)
        if (useStore.getState().file !== file) {
          return
        }
        updateInteractiveSegState({ tmpInteractiveSegMask: img })
      }
      img.src = blobUrl
    } catch (e) {
      toast({
        variant: "destructive",
        description: getErrorMessage(e),
      })
    } finally {
      // 图片切换路径由 setFile 复位，此处不复位，
      // 以免旧请求晚到的 finally 误清新一次请求的标志
      if (useStore.getState().file === file) {
        updateAppState({ isPluginRunning: false })
      }
    }
  }

  // 结束一次笔画：画布内松手（onPointerUp）和画布外松手（window mouseup）
  // 共用。重复调用是安全的：commit 之后 strokeRef 为空 / isInpainting 已置位。
  const finishStroke = () => {
    if (!hadDrawSomething()) {
      return
    }
    if (interactiveSegState.isInteractiveSeg) {
      return
    }
    if (isPanning) {
      return
    }
    if (!original) {
      return
    }
    const canvas = context?.canvas
    if (!canvas) {
      return
    }
    if (isInpainting) {
      return
    }
    if (!isDraging) {
      return
    }

    commitCurrentStroke()

    if (runMannually) {
      setIsDraging(false)
    } else {
      runInpainting()
    }
  }

  const onPointerUp = (ev: SyntheticEvent) => {
    if (isMidClick(ev)) {
      setIsPanning(false)
      return
    }
    finishStroke()
  }

  const onCanvasMouseUp = (ev: SyntheticEvent) => {
    if (interactiveSegState.isInteractiveSeg) {
      const xy = mouseXY(ev)
      const newClicks: number[][] = [...interactiveSegState.clicks]
      if (isRightClick(ev)) {
        newClicks.push([xy.x, xy.y, 0, newClicks.length])
      } else {
        newClicks.push([xy.x, xy.y, 1, newClicks.length])
      }
      runInteractiveSeg(newClicks)
      updateInteractiveSegState({ clicks: newClicks })
    }
  }

  const onMouseDown = (ev: SyntheticEvent) => {
    // 输入框/文本域 onFocus 会把 disableShortCuts 置 true，只有 blur 才复位。
    // 画布上的 mousedown 被 TransformWrapper 的平移处理 preventDefault 掉，
    // 浏览器不会自动让输入框失焦 —— 于是点过 NumberInput 再画一笔之后，
    // 所有全局快捷键都停在禁用状态。这里显式 blur 一次；画布自身及其内部
    // 控件不处理。
    const target = ev.target as HTMLElement | null
    const activeElement = document.activeElement as HTMLElement | null
    if (
      activeElement &&
      activeElement !== target &&
      !target?.contains(activeElement)
    ) {
      activeElement.blur()
    }
    if (isProcessing) {
      return
    }
    if (interactiveSegState.isInteractiveSeg) {
      return
    }
    if (isPanning) {
      return
    }
    if (!isOriginalLoaded) {
      return
    }
    const canvas = context?.canvas
    if (!canvas) {
      return
    }

    if (isRightClick(ev)) {
      return
    }

    if (isMidClick(ev)) {
      setIsPanning(true)
      return
    }

    setIsDraging(true)
    startStroke(mouseXY(ev))
  }

  // ---- 触屏手势（原生监听器，见下方 useEffect）----
  // 状态机：
  //  - single：单指绘制（或平移模式下交给库平移）
  //  - pending：多指刚落下，等待第一次 touchmove 判断意图
  //  - draw：一指定住、另一指拖动 → 用“在动的那根手指”继续绘制（保留触控板/触屏锚定绘制）
  //  - gesture：两根手指都在动 → 交给 react-zoom-pan-pinch 做缩放/平移
  // 普通滚轮（触控板双指滑动 / 鼠标滚轮）平移画布；Ctrl+滚轮（触控板捏合）由库缩放
  const panBy = useCallback((deltaX: number, deltaY: number) => {
    const viewport = viewportRef.current
    if (!viewport) {
      return
    }
    const { positionX, positionY, scale } = viewport.instance.transformState
    const x = positionX - deltaX
    const y = positionY - deltaY
    if (x === positionX && y === positionY) {
      return
    }
    viewport.instance.setTransformState(scale, x, y)
    setPanned(true)
  }, [])

  // 恒定速度缩放：在指定屏幕坐标锚点（通常为光标/视口中心）缩放固定倍数。
  // 缩放量只与倍数有关，不随缩放级别变化。
  const zoomAt = useCallback(
    (anchorX: number, anchorY: number, factor: number) => {
      const viewport = viewportRef.current
      if (!viewport) {
        return
      }
      const { instance } = viewport
      const content = instance.contentComponent
      if (!content) {
        return
      }
      const { scale, positionX, positionY } = instance.transformState
      const newScale = Math.min(
        Math.max(scale * factor, minScale * 0.3),
        MAX_SCALE
      )
      if (newScale === scale) {
        return
      }
      const rect = content.getBoundingClientRect()
      const anchorXInContent = (anchorX - rect.left) / scale
      const anchorYInContent = (anchorY - rect.top) / scale
      const scaleDiff = newScale - scale
      instance.setTransformState(
        newScale,
        positionX - anchorXInContent * scaleDiff,
        positionY - anchorYInContent * scaleDiff
      )
      setScale(newScale)
      setPanned(true)
    },
    [minScale]
  )

  // 取滚轮主轴位移：覆盖浏览器在部分平台把纵向滚动转成横向（如 Shift+滚轮）
  // 的行为。浏览器/操作系统已按用户的滚动方向设置翻转 delta 符号：
  // deltaY<0 恒等于“用户配置下的向上滚动”手势，因此直接以 delta 为准即可
  // 自动跟随自然滚动 / 经典滚动设置，无需额外检测。
  const getWheelDelta = useCallback((event: WheelEvent) => {
    return Math.abs(event.deltaX) > Math.abs(event.deltaY)
      ? event.deltaX
      : event.deltaY
  }, [])

  // 恒定速度缩放：缩放量只与 deltaY（捏合/滚轮位移）成正比，
  // 不随缩放级别变化，绕光标所在位置缩放。
  const zoomByWheel = useCallback(
    (event: WheelEvent) => {
      const factor = Math.exp(-getWheelDelta(event) * WHEEL_ZOOM_SPEED)
      zoomAt(event.clientX, event.clientY, factor)
    },
    [getWheelDelta, zoomAt]
  )

  // Page Up / Page Down 键盘缩放：绕视口中心缩放
  const zoomByKeys = useCallback(
    (zoomIn: boolean) => {
      zoomAt(
        windowCenterX,
        windowCenterY,
        zoomIn ? KEY_ZOOM_FACTOR : 1 / KEY_ZOOM_FACTOR
      )
    },
    [zoomAt, windowCenterX, windowCenterY]
  )

  useHotKey(
    "PageUp",
    (keyboardEvent) => {
      keyboardEvent.preventDefault()
      zoomByKeys(true)
    },
    [zoomByKeys]
  )

  useHotKey(
    "PageDown",
    (keyboardEvent) => {
      keyboardEvent.preventDefault()
      zoomByKeys(false)
    },
    [zoomByKeys]
  )

  const handleUndo = (keyboardEvent: KeyboardEvent | SyntheticEvent) => {
    keyboardEvent.preventDefault()
    undo()
  }
  useHotKey("meta+z,ctrl+z", handleUndo)

  const handleRedo = (keyboardEvent: KeyboardEvent | SyntheticEvent) => {
    keyboardEvent.preventDefault()
    redo()
  }
  useHotKey("shift+ctrl+z,shift+meta+z", handleRedo)

  useKeyPressEvent(
    "Tab",
    (ev) => {
      ev?.preventDefault()
      ev?.stopPropagation()
      if (hadRunInpainting()) {
        setShowOriginal(() => {
          trackedTimeout(() => {
            setSliderPos(100)
          }, 10)
          return true
        })
      }
    },
    (ev) => {
      ev?.preventDefault()
      ev?.stopPropagation()
      if (hadRunInpainting()) {
        trackedTimeout(() => {
          setSliderPos(0)
        }, 10)
        trackedTimeout(() => {
          setShowOriginal(false)
        }, COMPARE_SLIDER_DURATION_MS)
      }
    }
  )

  const download = useCallback(async () => {
    if (file === undefined) {
      return
    }
    // 导出走 /export 的唯一编码出口。revision 可用时直接用服务端
    // canonical 像素（掩膜外零重压缩），失效才回传 render 字节；本地只有
    // 有损显示预览时报错，避免把降分辨率的图静默存盘。
    const exportRender = (render: DisplayImage) =>
      exportImage(getRenderRevision(render.src), () => {
        if (render.preview) {
          throw editSessionExpiredError()
        }
        return srcToFile(render.src, file.name, file.type)
      })

    if (enableAutoSaving && renders.length > 0) {
      try {
        const lastRender = renders[renders.length - 1]
        // 保存名的扩展名以导出响应的真实类型为准（CONS-3）
        const { blob, mimeType } = await exportRender(lastRender)
        await saveBlobToOutput(blob, file.name, mimeType)
        toast({
          description: t("editor.saveImageSuccess"),
        })
      } catch (e) {
        toast({
          variant: "destructive",
          title: t("common.somethingWentWrong"),
          description: getErrorMessage(e),
        })
      }
      return
    }

    // TODO: download to output directory
    const curRender = renders[renders.length - 1]
    if (curRender) {
      const { blob, mimeType } = await exportRender(curRender)
      const name = buildDownloadName(file.name, "_cleanup", mimeType)
      const url = URL.createObjectURL(blob)
      downloadImage(url, name)
      setTimeout(() => URL.revokeObjectURL(url), 10_000)
    } else {
      // FE-2/D-14：还没有任何渲染结果（例如刚打开图片就按 Ctrl+S）时
      // 回落下载原图，而不是读 undefined.src 抛 TypeError
      const originalUrl = URL.createObjectURL(file)
      downloadImage(
        originalUrl,
        buildDownloadName(file.name, "_cleanup", file.type)
      )
      setTimeout(() => URL.revokeObjectURL(originalUrl), 10_000)
    }
    if (enableDownloadMask) {
      // mask 是 0/255 二值图，JPEG 的有损压缩会污染边缘 → 恒定 PNG（CONS-3）
      const maskFileName = buildDownloadName(file.name, "_mask", "image/png")

      const maskCanvas = generateMask(imageWidth, imageHeight, lineGroups)
      // 同样走 toBlob：同步的 toDataURL 要在主线程上把整张全分辨率掩膜
      // 编码成 PNG（实测 66ms / 952ms），Ctrl+S 会明显卡一下
      const maskBlob = await canvasToBlob(maskCanvas, "image/png")
      const maskUrl = URL.createObjectURL(maskBlob)
      // Create a link
      const aDownloadLink = document.createElement("a")
      // Add the name of the file to the link
      aDownloadLink.download = maskFileName
      // Attach the data to the link
      aDownloadLink.href = maskUrl
      aDownloadLink.style.display = "none"
      // 需先挂载再 click，否则部分浏览器不会触发下载
      document.body.appendChild(aDownloadLink)
      aDownloadLink.click()
      setTimeout(() => {
        aDownloadLink.remove()
        URL.revokeObjectURL(maskUrl)
      }, 10_000)
    }
  }, [
    file,
    enableAutoSaving,
    renders,
    enableDownloadMask,
    imageHeight,
    imageWidth,
    lineGroups,
    t,
    toast,
  ])

  useHotKey("meta+s,ctrl+s", download)

  const toggleShowBrush = (newState: boolean) => {
    if (newState !== showBrush && !isPanning && !isCropperExtenderResizing) {
      setShowBrush(newState)
    }
  }

  const getCursor = useCallback(() => {
    if (isProcessing) {
      return "default"
    }
    if (isPanning) {
      return "grab"
    }
    if (showBrush && interactiveSegState.isInteractiveSeg) {
      return "crosshair"
    }
    if (showBrush) {
      return "none"
    }
    return undefined
  }, [showBrush, isPanning, isProcessing, interactiveSegState.isInteractiveSeg])

  // 键盘/滑块改完笔刷后在窗口中心闪一个参考圆：画笔游标只在指针压着画布时
  // 可见，导入图片后指针通常还在文件对话框/工具栏上，没有这个提示的话
  // [ / ] 看起来像没生效，要等落笔画完第一笔才看到尺寸变了。
  const showBrushSizePreview = useCallback(() => {
    if (showRefBrush) {
      return
    }
    setShowRefBrush(true)
    trackedTimeout(() => {
      setShowRefBrush(false)
    }, 10000)
  }, [showRefBrush, trackedTimeout])

  useHotKey(
    "BracketLeft,ArrowLeft,ArrowUp",
    () => {
      decreaseBaseBrushSize()
      showBrushSizePreview()
    },
    [decreaseBaseBrushSize, showBrushSizePreview]
  )

  useHotKey(
    "BracketRight,ArrowRight,ArrowDown",
    () => {
      increaseBaseBrushSize()
      showBrushSizePreview()
    },
    [increaseBaseBrushSize, showBrushSizePreview]
  )

  // Manual Inpainting Hotkey
  useHotKey(
    "shift+r",
    () => {
      if (runMannually && hadDrawSomething()) {
        runInpainting()
      }
    },
    [runMannually, runInpainting, hadDrawSomething]
  )

  useHotKey(
    "ctrl+c,meta+c",
    async () => {
      const hasPermission = await askWritePermission()
      if (hasPermission && renders.length > 0) {
        // 显示画布是按显示分辨率缩小的，这里按原图分辨率重新生成，避免拷到低清掩膜
        if (imageWidth > 0 && imageHeight > 0) {
          const fullRes = generateMask(imageWidth, imageHeight, [
            curLineGroup,
          ])
          await copyCanvasImage(fullRes)
          toast({
            title: t("editor.copyResultToClipboard"),
          })
        }
      }
    },
    [renders, imageWidth, imageHeight, curLineGroup, t]
  )

  // Toggle clean/zoom tool on spacebar.
  useKeyPressEvent(
    " ",
    (ev) => {
      if (!disableShortCuts) {
        ev?.preventDefault()
        ev?.stopPropagation()
        spacePressedRef.current = true
        setShowBrush(false)
        setIsPanning(true)
      }
    },
    (ev) => {
      if (!disableShortCuts) {
        ev?.preventDefault()
        ev?.stopPropagation()
        spacePressedRef.current = false
        setShowBrush(true)
        setIsPanning(false)
      }
    }
  )

  useEffect(() => {
    const handleKeyUp = (ev: KeyboardEvent) => {
      if (ev.key === SHORTCUT_KEY_CHANGE_BRUSH_SIZE) {
        setIsChangingBrushSizeByWheel(false)
      }
      if (ev.key === " ") {
        spacePressedRef.current = false
      }
    }

    const handleBlur = () => {
      setIsChangingBrushSizeByWheel(false)
      spacePressedRef.current = false
    }

    window.addEventListener("keyup", handleKeyUp)
    window.addEventListener("blur", handleBlur)

    return () => {
      window.removeEventListener("keyup", handleKeyUp)
      window.removeEventListener("blur", handleBlur)
    }
  }, [])

  useKeyPressEvent(
    SHORTCUT_KEY_CHANGE_BRUSH_SIZE,
    (ev) => {
      if (!disableShortCuts) {
        ev?.preventDefault()
        ev?.stopPropagation()
        setIsChangingBrushSizeByWheel(true)
      }
    },
    (ev) => {
      if (!disableShortCuts) {
        ev?.preventDefault()
        ev?.stopPropagation()
        setIsChangingBrushSizeByWheel(false)
      }
    }
  )

  const getCurScale = (): number => {
    let s = minScale
    if (viewportRef.current?.instance?.transformState.scale !== undefined) {
      s = viewportRef.current?.instance?.transformState.scale
    }
    return s!
  }

  const getBrushStyle = (_x: number, _y: number) => {
    const curScale = getCurScale()
    return {
      width: `${brushSize * curScale}px`,
      height: `${brushSize * curScale}px`,
      left: `${_x}px`,
      top: `${_y}px`,
      transform: "translate(-50%, -50%)",
    }
  }

  const renderBrush = (style: CSSProperties) => {
    return (
      <div
        className="absolute rounded-[50%] border-[1px] border-[solid] border-[#ffcc00] pointer-events-none bg-[#ffcc00bb]"
        style={style}
      />
    )
  }

  const handleSliderChange = (value: number) => {
    setBaseBrushSize(value)
    showBrushSizePreview()
  }

  const renderCanvas = () => {
    return (
      <TransformWrapper
        ref={(r) => {
          if (r) {
            viewportRef.current = r
          }
        }}
        panning={{ disabled: !isPanning, velocityDisabled: true }}
        // wheel 处理全部交给外部原生监听器（普通滚轮平移、Ctrl+滚轮/捏合恒定速度缩放），
        // 禁用库自带的 wheel 缩放，避免它 stopPropagation 抢占事件
        wheel={{ disabled: true }}
        centerZoomedOut
        alignmentAnimation={{ disabled: true }}
        centerOnInit
        limitToBounds={false}
        doubleClick={{ disabled: true }}
        initialScale={minScale}
        minScale={minScale * 0.3}
        maxScale={50}
        onPanning={() => {
          if (!panned) {
            setPanned(true)
          }
        }}
        onPinching={() => {
          if (!panned) {
            setPanned(true)
          }
        }}
        onZoom={(ref) => {
          setScale(ref.state.scale)
        }}
      >
        <TransformComponent
          contentStyle={{
            visibility: initialCentered ? "visible" : "hidden",
          }}
        >
          <div className="grid [grid-template-areas:'editor-content'] gap-y-4">
            <canvas
              className="[grid-area:editor-content]"
              style={{
                clipPath: `inset(0 ${sliderPos}% 0 0)`,
                transition: `clip-path ${COMPARE_SLIDER_DURATION_MS}ms`,
                // 位图可能比原图小（见 IMAGE_CANVAS_MAX_PIXELS），用 CSS 尺寸把布局
                // 盒子撑回原图大小，坐标系和缩放行为保持不变（与掩膜画布同一套做法）
                width: `${imageWidth}px`,
                height: `${imageHeight}px`,
              }}
              ref={(r) => {
                if (r && !imageContext) {
                  const ctx = r.getContext("2d")
                  if (ctx) {
                    setImageContext(ctx)
                  }
                }
              }}
            />
            <canvas
              className={cn(
                "[grid-area:editor-content]",
                isProcessing
                  ? "pointer-events-none animate-pulse duration-600"
                  : ""
              )}
              style={{
                cursor: getCursor(),
                clipPath: `inset(0 ${sliderPos}% 0 0)`,
                transition: `clip-path ${COMPARE_SLIDER_DURATION_MS}ms`,
                // 位图可能比原图小（见 MASK_CANVAS_MAX_PIXELS），
                // 用 CSS 尺寸把布局盒子撑回原图大小，坐标系和缩放行为保持不变
                width: `${imageWidth}px`,
                height: `${imageHeight}px`,
              }}
              onContextMenu={(e) => {
                e.preventDefault()
              }}
              onMouseOver={() => {
                toggleShowBrush(true)
                setShowRefBrush(false)
              }}
              onFocus={() => toggleShowBrush(true)}
              onMouseLeave={() => toggleShowBrush(false)}
              onMouseDown={onMouseDown}
              onMouseUp={onCanvasMouseUp}
              onMouseMove={onMouseDrag}
              ref={(r) => {
                canvasRef.current = r
                if (r && !context) {
                  // 不要加 desynchronized：Firefox 并没有实现低延迟画布路径，
                  // 只会让这个画布走上一条对大尺寸画布很不利的合成路径
                  const ctx = r.getContext("2d")
                  if (ctx) {
                    setContext(ctx)
                  }
                }
              }}
            />
            <div
              className="[grid-area:editor-content] pointer-events-none grid [grid-template-areas:'original-image-content']"
              style={{
                width: `${imageWidth}px`,
                height: `${imageHeight}px`,
              }}
            >
              {showOriginal && (
                <>
                  <div
                    className="[grid-area:original-image-content] z-10 bg-primary h-full w-[6px] justify-self-end"
                    style={{
                      marginRight: `${sliderPos}%`,
                      transition: `margin-right ${COMPARE_SLIDER_DURATION_MS}ms`,
                    }}
                  />
                  <canvas
                    className="[grid-area:original-image-content]"
                    aria-label="original"
                    ref={originalCanvasRef}
                    style={{
                      width: `${imageWidth}px`,
                      height: `${imageHeight}px`,
                    }}
                  />
                </>
              )}
            </div>
          </div>

          <Cropper
            maxHeight={imageHeight}
            maxWidth={imageWidth}
            minHeight={Math.min(512, imageHeight)}
            minWidth={Math.min(512, imageWidth)}
            scale={getCurScale()}
            show={showCropper}
          />

          <Extender
            minHeight={Math.min(512, imageHeight)}
            minWidth={Math.min(512, imageWidth)}
            scale={getCurScale()}
            show={showExtender}
          />

          {interactiveSegState.isInteractiveSeg ? (
            <InteractiveSegPoints />
          ) : (
            <></>
          )}
        </TransformComponent>
      </TransformWrapper>
    )
  }

  // 原生 touch 监听器通过 latestRef 读取最新状态/函数
  latestRef.current = {
    context,
    isProcessing,
    isPanning,
    isInpainting,
    isDraging,
    isOriginalLoaded,
    brushSize,
    runMannually,
    originalSrc: original?.src ?? "",
    isInteractiveSeg: interactiveSegState.isInteractiveSeg,
    clicks: interactiveSegState.clicks,
    startStroke,
    pushStrokePoint,
    commitCurrentStroke,
    cancelCurrentStroke,
    runInteractiveSeg,
    runInpainting,
    updateInteractiveSegState,
    setIsDraging,
    finishStroke,
  }

  // 触屏手势（原生非 passive 监听器，绕开 React passive 限制）：
  // 支持“一指定住、另一指拖动绘制”（触控板面积不够 / 触屏锚定），
  // 同时保留双指捏合缩放与双指平移。
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) {
      return
    }

    const clearPendingSingleTouch = () => {
      const pending = pendingSingleTouchRef.current
      if (pending?.timer) {
        clearTimeout(pending.timer)
      }
      pendingSingleTouchRef.current = null
    }

    // 单指落笔前先等 TOUCH_DRAW_START_DELAY_MS：期间落下的第二根手指把这次
    // 触摸变成捏合，计时器随之作废，画布上不会留下任何笔迹。
    const startPendingSingleTouch = (t: Touch) => {
      clearPendingSingleTouch()
      const pending = {
        id: t.identifier,
        start: touchPointXY(t, canvas),
        points: [] as Point[],
        timer: null as ReturnType<typeof setTimeout> | null,
      }
      pendingSingleTouchRef.current = pending
      pending.timer = setTimeout(() => {
        if (pendingSingleTouchRef.current !== pending) {
          return
        }
        pendingSingleTouchRef.current = null
        const cur = latestRef.current
        if (!cur || cur.isProcessing || touchModeRef.current !== "single") {
          return
        }
        drawingTouchIdRef.current = pending.id
        cur.setIsDraging(true)
        cur.startStroke(pending.start)
        for (const pt of pending.points) {
          cur.pushStrokePoint(pt)
        }
      }, TOUCH_DRAW_START_DELAY_MS)
    }

    const onTouchStart = (event: TouchEvent) => {
      event.preventDefault()
      const latest = latestRef.current
      if (!latest || latest.isProcessing) {
        return
      }
      const { touches } = event
      if (touches.length > 1) {
        // 多指落下：先取消可能已开始的单指笔画（避免误画一个点），
        // 记录所有手指位置，等第一次 touchmove 判断意图（锚定绘制会在此后重新起笔）
        latest.cancelCurrentStroke()
        clearPendingSingleTouch()
        touchModeRef.current = "pending"
        touchPendingSinceRef.current = null
        touchAnchorStartRef.current = null
        touchPositionsRef.current.clear()
        for (const t of touches) {
          touchPositionsRef.current.set(t.identifier, {
            x: t.clientX,
            y: t.clientY,
          })
        }
        return
      }
      // 单指
      const t = touches[0]
      touchModeRef.current = "single"
      touchPendingSinceRef.current = null
      touchAnchorStartRef.current = null
      touchPositionsRef.current.clear()
      touchPositionsRef.current.set(t.identifier, {
        x: t.clientX,
        y: t.clientY,
      })
      drawingTouchIdRef.current = t.identifier
      if (latest.isInteractiveSeg) {
        return
      }
      if (latest.isPanning) {
        return
      }
      if (!latest.isOriginalLoaded) {
        return
      }
      if (!latest.context?.canvas) {
        return
      }
      startPendingSingleTouch(t)
    }

    const onTouchMove = (event: TouchEvent) => {
      event.preventDefault()
      const latest = latestRef.current
      if (!latest || latest.isProcessing) {
        return
      }
      const { touches } = event
      const mode = touchModeRef.current
      if (mode === "single") {
        const t = touches[0]
        touchPositionsRef.current.set(t.identifier, {
          x: t.clientX,
          y: t.clientY,
        })
        if (latest.isPanning || latest.isInteractiveSeg) {
          return
        }
        const pending = pendingSingleTouchRef.current
        if (pending) {
          // 还没到起笔延迟：先攒点，抬手时（或计时器到点后）一次性画出
          pending.points.push(touchPointXY(t, canvas))
          return
        }
        if (!latest.isDraging && !strokeRef.current) {
          return
        }
        latest.pushStrokePoint(touchPointXY(t, canvas))
        return
      }
      if (mode === "pending") {
        // 位移始终相对“多指落下的那一刻”计算（不更新基准点），
        // 以便慢速拖动也能累积到阈值，同时避免误判捏合。
        const decision = decideTouchGesture({
          mode: "pending",
          startPoints: Array.from(touchPositionsRef.current, ([id, p]) => ({
            id,
            x: p.x,
            y: p.y,
          })),
          currentPoints: Array.from(touches).map((t) => ({
            id: t.identifier,
            x: t.clientX,
            y: t.clientY,
          })),
          pendingSince: touchPendingSinceRef.current,
          now: performance.now(),
          canDraw: !latest.isPanning && !latest.isInteractiveSeg,
          moveThreshold: TOUCH_MOVE_THRESHOLD,
          anchorThreshold: TOUCH_ANCHOR_THRESHOLD,
          dwellMs: TOUCH_DRAW_DWELL_MS,
        })
        touchPendingSinceRef.current = decision.pendingSince
        if (decision.mode === "draw") {
          // 一根手指按住不动、另一根拖动且持续超过 dwell → 视为绘制
          touchModeRef.current = "draw"
          drawingTouchIdRef.current = decision.drawingId
          touchAnchorStartRef.current = decision.anchorStart
          for (const t of touches) {
            touchPositionsRef.current.set(t.identifier, {
              x: t.clientX,
              y: t.clientY,
            })
          }
          // 丢弃以按住指头为起点的那段笔画，从当前移动指头重新开始
          latest.cancelCurrentStroke()
          latest.setIsDraging(true)
          const movingTouch = Array.from(touches).find(
            (t) => t.identifier === decision.drawingId
          )
          if (movingTouch) {
            latest.startStroke(touchPointXY(movingTouch, canvas))
          }
          // 阻止库把这次多指当作 pinch
          event.stopPropagation()
          return
        }
        if (decision.mode === "gesture") {
          // 明显是两根手指一起动 → 手势，交给库处理缩放/平移
          for (const t of touches) {
            touchPositionsRef.current.set(t.identifier, {
              x: t.clientX,
              y: t.clientY,
            })
          }
          touchModeRef.current = "gesture"
          touchAnchorStartRef.current = null
          latest.cancelCurrentStroke()
          return
        }
        // 位移还不够明显，继续留在 pending，等下一次 touchmove 再判断
        return
      }
      if (mode === "draw") {
        const decision = decideTouchGesture({
          mode: "draw",
          startPoints: [],
          currentPoints: Array.from(touches).map((t) => ({
            id: t.identifier,
            x: t.clientX,
            y: t.clientY,
          })),
          drawingId: drawingTouchIdRef.current,
          anchorStart: touchAnchorStartRef.current,
          pendingSince: null,
          now: performance.now(),
          canDraw: true,
          moveThreshold: TOUCH_MOVE_THRESHOLD,
          anchorThreshold: TOUCH_ANCHOR_THRESHOLD,
          dwellMs: TOUCH_DRAW_DWELL_MS,
        })
        if (decision.mode !== "draw") {
          // 锚定指被拉开了：这是捏合而不是锚定绘制，取消刚画出的临时笔迹
          for (const t of touches) {
            touchPositionsRef.current.set(t.identifier, {
              x: t.clientX,
              y: t.clientY,
            })
          }
          touchModeRef.current = "gesture"
          drawingTouchIdRef.current = null
          touchAnchorStartRef.current = null
          latest.cancelCurrentStroke()
          latest.setIsDraging(false)
          return
        }
        for (const t of touches) {
          touchPositionsRef.current.set(t.identifier, {
            x: t.clientX,
            y: t.clientY,
          })
        }
        const t = Array.from(touches).find(
          (touch) => touch.identifier === decision.drawingId
        )
        if (t && latest.isDraging) {
          latest.pushStrokePoint(touchPointXY(t, canvas))
        }
        event.stopPropagation()
        return
      }
      if (mode === "gesture") {
        for (const t of touches) {
          touchPositionsRef.current.set(t.identifier, {
            x: t.clientX,
            y: t.clientY,
          })
        }
        return
      }
    }

    const onTouchEnd = (event: TouchEvent) => {
      const latest = latestRef.current
      if (!latest) {
        return
      }
      const { touches, changedTouches } = event
      const changed = changedTouches[0]
      const mode = touchModeRef.current
      if (mode === "single") {
        const drawingId = drawingTouchIdRef.current ?? changed.identifier
        touchPositionsRef.current.delete(changed.identifier)
        if (touches.length === 0) {
          touchModeRef.current = null
          drawingTouchIdRef.current = null
          touchPendingSinceRef.current = null
          touchAnchorStartRef.current = null
          if (latest.isInteractiveSeg) {
            const xy = touchPointXY(changed, canvas)
            const newClicks = [...latest.clicks]
            newClicks.push([xy.x, xy.y, 1, newClicks.length])
            latest.runInteractiveSeg(newClicks)
            latest.updateInteractiveSegState({ clicks: newClicks })
            return
          }
          if (latest.isPanning || latest.isInpainting) {
            return
          }
          // 起笔延迟还没到就抬手：当成一次点按，把缓存下来的点一次性落到掩膜上
          const pending = pendingSingleTouchRef.current
          if (pending && pending.id === drawingId) {
            clearPendingSingleTouch()
            if (!latest.originalSrc || !latest.context?.canvas) {
              return
            }
            latest.setIsDraging(true)
            latest.startStroke(pending.start)
            for (const pt of pending.points) {
              latest.pushStrokePoint(pt)
            }
            const lastTouch = lastTouchPoint(changedTouches, drawingId)
            if (lastTouch) {
              latest.pushStrokePoint(touchPointXY(lastTouch, canvas))
            }
            latest.setIsDraging(false)
            latest.commitCurrentStroke()
            if (!latest.runMannually) {
              latest.runInpainting()
            }
            return
          }
          if (!latest.isDraging || !strokeRef.current) {
            return
          }
          if (!latest.originalSrc || !latest.context?.canvas) {
            return
          }
          // touchmove 会被浏览器合并/节流，抬手位置可能比最后一个 move 更靠前：
          // commit 前用 changedTouches 里那只绘制指补一个点。
          const lastTouch = lastTouchPoint(changedTouches, drawingId)
          if (lastTouch) {
            latest.pushStrokePoint(touchPointXY(lastTouch, canvas))
          }
          latest.setIsDraging(false)
          latest.commitCurrentStroke()
          if (!latest.runMannually) {
            latest.runInpainting()
          }
          return
        }
        // 还有手指按着，继续按单指处理
        const remaining = Array.from(touches)[0]
        if (pendingSingleTouchRef.current?.id === changed.identifier) {
          // 起笔的那根手指只按了一下就被另一根手指接替：这次触摸放弃绘制
          clearPendingSingleTouch()
        }
        drawingTouchIdRef.current = remaining.identifier
        touchPositionsRef.current.set(remaining.identifier, {
          x: remaining.clientX,
          y: remaining.clientY,
        })
        return
      }
      if (mode === "pending") {
        touchPositionsRef.current.delete(changed.identifier)
        touchPendingSinceRef.current = null
        touchAnchorStartRef.current = null
        if (touches.length === 0) {
          touchModeRef.current = null
        } else if (touches.length === 1) {
          touchModeRef.current = "single"
          const remaining = Array.from(touches)[0]
          drawingTouchIdRef.current = remaining.identifier
          touchPositionsRef.current.clear()
          touchPositionsRef.current.set(remaining.identifier, {
            x: remaining.clientX,
            y: remaining.clientY,
          })
        }
        return
      }
      if (mode === "draw") {
        touchPositionsRef.current.delete(changed.identifier)
        if (changed.identifier === drawingTouchIdRef.current) {
          // 绘制手指抬起 → 提交笔画
          touchModeRef.current = null
          drawingTouchIdRef.current = null
          touchPendingSinceRef.current = null
          touchAnchorStartRef.current = null
          if (
            !latest.isPanning &&
            !latest.isInpainting &&
            latest.isDraging &&
            strokeRef.current
          ) {
            // 同 single 分支：抬手位置可能比最后一次 touchmove 更靠前
            latest.pushStrokePoint(touchPointXY(changed, canvas))
            latest.setIsDraging(false)
            latest.commitCurrentStroke()
            if (!latest.runMannually) {
              latest.runInpainting()
            }
          }
        } else {
          // 按住的手指抬起，绘制手指还在 → 用剩下那根手指继续（已没有锚定指）
          touchAnchorStartRef.current = null
          const remaining = Array.from(touches).find(
            (t) => t.identifier !== changed.identifier
          )
          if (remaining) {
            drawingTouchIdRef.current = remaining.identifier
            touchPositionsRef.current.set(remaining.identifier, {
              x: remaining.clientX,
              y: remaining.clientY,
            })
          }
        }
        return
      }
      if (mode === "gesture") {
        for (const t of changedTouches) {
          touchPositionsRef.current.delete(t.identifier)
        }
        if (touches.length === 0) {
          touchModeRef.current = null
          touchPendingSinceRef.current = null
          touchAnchorStartRef.current = null
        }
      }
    }

    const onTouchCancel = () => {
      clearPendingSingleTouch()
      touchPositionsRef.current.clear()
      touchModeRef.current = null
      drawingTouchIdRef.current = null
      touchPendingSinceRef.current = null
      touchAnchorStartRef.current = null
      latestRef.current?.cancelCurrentStroke()
    }

    canvas.addEventListener("touchstart", onTouchStart, { passive: false })
    canvas.addEventListener("touchmove", onTouchMove, { passive: false })
    canvas.addEventListener("touchend", onTouchEnd)
    canvas.addEventListener("touchcancel", onTouchCancel)
    return () => {
      clearPendingSingleTouch()
      canvas.removeEventListener("touchstart", onTouchStart)
      canvas.removeEventListener("touchmove", onTouchMove)
      canvas.removeEventListener("touchend", onTouchEnd)
      canvas.removeEventListener("touchcancel", onTouchCancel)
    }
  }, [])

  // 在 header/侧栏等画布外松开鼠标时，canvas/容器都收不到 mouseup，
  // isDraging 与 strokeRef 会一直活着（回到画布只移动就继续画 ghost 笔迹）。
  // window 级监听器保证只在真正松开时结束一次笔画。
  useEffect(() => {
    const onWindowMouseUp = () => {
      latestRef.current?.finishStroke()
    }
    window.addEventListener("mouseup", onWindowMouseUp)
    return () => window.removeEventListener("mouseup", onWindowMouseUp)
  }, [])

  // 滚轮处理：普通滚轮（无 Ctrl）→ 平移；Ctrl+滚轮/触控板捏合 → 由库缩放；
  // Alt+滚轮（SHORTCUT_KEY_CHANGE_BRUSH_SIZE 按下）→ 调整画笔大小。
  // 用原生非 passive 监听器，保证 preventDefault 生效（React 的 onWheel 是 passive 的）。
  useEffect(() => {
    const container = containerRef.current
    if (!container) {
      return
    }
    const onWheel = (event: WheelEvent) => {
      if (isChangingBrushSizeByWheel) {
        const { deltaY } = event
        if (deltaY > 0) {
          increaseBaseBrushSize()
        } else if (deltaY < 0) {
          decreaseBaseBrushSize()
        }
        event.preventDefault()
        return
      }
      if (spacePressedRef.current) {
        // Space+滚轮：缩放（方向跟随用户滚动设置，见 getWheelDelta 注释）
        zoomByWheel(event)
        event.preventDefault()
        return
      }
      if (event.shiftKey) {
        // Shift+滚轮：横向平移照片（保留浏览器横向滚动的习惯）
        panBy(getWheelDelta(event), 0)
        event.preventDefault()
        return
      }
      if (event.ctrlKey) {
        // 触控板捏合 / Ctrl+滚轮：恒定速度缩放
        zoomByWheel(event)
        event.preventDefault()
        return
      }
      panBy(event.deltaX, event.deltaY)
      event.preventDefault()
    }
    // React 在 root 上绑定的 touchstart/touchmove 是 passive 的，无法 preventDefault。
    // 这里用原生非 passive 监听器阻止浏览器默认行为与兼容 mouse 事件，
    // 避免触屏操作同时触发 onMouseDown/onMouseDrag 造成双重绘制。
    // 工具栏是容器的子节点，必须放行：否则 Chrome 不再补发 click，
    // 触屏上按钮全部失效（滑块走 pointerdown，所以不受影响）。
    const isToolbarTouch = (target: EventTarget | null) =>
      target instanceof Node && !!toolbarRef.current?.contains(target)
    const onNativeTouchStart = (event: TouchEvent) => {
      if (isToolbarTouch(event.target)) {
        return
      }
      event.preventDefault()
    }
    const onNativeTouchMove = (event: TouchEvent) => {
      if (isToolbarTouch(event.target)) {
        return
      }
      event.preventDefault()
    }

    container.addEventListener("wheel", onWheel, { passive: false })
    container.addEventListener("touchstart", onNativeTouchStart, {
      passive: false,
    })
    container.addEventListener("touchmove", onNativeTouchMove, {
      passive: false,
    })
    return () => {
      container.removeEventListener("wheel", onWheel)
      container.removeEventListener("touchstart", onNativeTouchStart)
      container.removeEventListener("touchmove", onNativeTouchMove)
    }
  }, [
    isChangingBrushSizeByWheel,
    panBy,
    zoomByWheel,
    getWheelDelta,
    increaseBaseBrushSize,
    decreaseBaseBrushSize,
  ])

  return (
    <div
      ref={containerRef}
      className="flex w-screen h-screen justify-center items-center"
      style={{ touchAction: "none" }}
      aria-hidden="true"
      onMouseMove={onMouseMove}
      onMouseUp={onPointerUp}
    >
      {renderCanvas()}
      <div
        ref={brushCursorRef}
        className="absolute rounded-[50%] border-[1px] border-[solid] border-[#ffcc00] pointer-events-none bg-[#ffcc00bb]"
        style={{
          left: 0,
          top: 0,
          width: `${brushSize * getCurScale()}px`,
          height: `${brushSize * getCurScale()}px`,
          opacity: isBrushVisible ? 1 : 0,
          transform: "translate(-50%, -50%)",
        }}
      />
      {showRefBrush && renderBrush(getBrushStyle(windowCenterX, windowCenterY))}

      <div
        ref={toolbarRef}
        // 眼睛按钮靠按住预览原图，长按在移动端会同时触发浏览器的长按菜单
        // （保存图片/复制），这里连同工具栏其它按钮一起关掉：contextmenu
        // 拦 Chrome/Android 的长按菜单，-webkit-touch-callout 拦 iOS 的 callout，
        // select-none 拦长按选中文本
        onContextMenu={(event) => event.preventDefault()}
        className="fixed flex flex-wrap max-w-[calc(100vw-1rem)] bottom-5 border border-divider px-4 py-2 rounded-[var(--mx-r)] gap-x-8 gap-y-2 items-center justify-center backdrop-blur-[24px] backdrop-saturate-[1.8] bg-background/70 shadow-mx-3 select-none [-webkit-touch-callout:none]"
      >
        <Slider
          className="w-48"
          defaultValue={[50]}
          min={MIN_BRUSH_SIZE}
          max={MAX_BRUSH_SIZE}
          step={1}
          tabIndex={-1}
          value={[baseBrushSize]}
          onValueChange={(vals) => handleSliderChange(vals[0])}
          onClick={() => setShowRefBrush(false)}
        />
        <div className="flex gap-2">
          <IconButton
            tooltip={t("editor.resetZoomPan")}
            disabled={scale === minScale && panned === false}
            onClick={resetZoom}
          >
            <Expand />
          </IconButton>
          <IconButton
            tooltip={t("editor.undo")}
            onClick={handleUndo}
            disabled={undoDisabled}
          >
            <Undo />
          </IconButton>
          <IconButton
            tooltip={t("editor.redo")}
            onClick={handleRedo}
            disabled={redoDisabled}
          >
            <Redo />
          </IconButton>
          <IconButton
            tooltip={t("editor.showOriginalImage")}
            onPointerDown={(ev) => {
              ev.preventDefault()
              setShowOriginal(() => {
                trackedTimeout(() => {
                  setSliderPos(100)
                }, 10)
                return true
              })
            }}
            onPointerUp={() => {
              trackedTimeout(() => {
                // 防止快速点击 show original image 按钮时图片消失
                setSliderPos(0)
              }, 10)

              trackedTimeout(() => {
                setShowOriginal(false)
              }, COMPARE_SLIDER_DURATION_MS)
            }}
            disabled={renders.length === 0}
          >
            <Eye />
          </IconButton>
          <IconButton
            tooltip={t("editor.saveImage")}
            disabled={!renders.length}
            onClick={download}
          >
            <Download />
          </IconButton>

          {enableManualInpainting && modelType === "inpaint" ? (
            <IconButton
              tooltip={t("editor.runInpainting")}
              disabled={
                isProcessing || (!hadDrawSomething() && extraMasks.length === 0)
              }
              onClick={() => {
                runInpainting()
              }}
            >
              <Eraser />
            </IconButton>
          ) : (
            <></>
          )}
        </div>
      </div>
    </div>
  )
}
