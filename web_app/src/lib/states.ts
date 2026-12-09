import { persist } from "zustand/middleware"
import { shallow } from "zustand/shallow"
import { immer } from "zustand/middleware/immer"
import { castDraft } from "immer"
import { createWithEqualityFn } from "zustand/traditional"
import i18n from "./i18n"
import {
  AdjustMaskOperate,
  CV2Flag,
  DisplayImage,
  ExtenderDirection,
  LDMSampler,
  Line,
  LineGroup,
  MediaRef,
  ModelInfo,
  PluginParams,
  PowerPaintTask,
  ServerConfig,
  Size,
  SortBy,
  SortOrder,
} from "./types"
import {
  BRUSH_COLOR,
  DEFAULT_BRUSH_SIZE,
  DEFAULT_NEGATIVE_PROMPT,
  MAX_BRUSH_SIZE,
  MIN_BRUSH_SIZE,
  MODEL_TYPE_INPAINT,
  PAINT_BY_EXAMPLE,
  RENDER_HISTORY_MAX_PIXELS,
} from "./const"
import {
  blobToImage,
  canvasToBlob,
  canvasToImage,
  compositeImagePatch,
  createDisplayImage,
  generateMask,
  generateMaskPreview,
  getErrorMessage,
  lineGroupToMaskStrokes,
  loadImage,
  releaseDisplayImage,
  srcToFile,
} from "./utils"
import inpaint, {
  exportImage,
  getGenInfo,
  httpStatus,
  postAdjustMask,
  runPlugin,
} from "./api"

const _activeBlobUrls = new Set<string>()
// 无损盒子：render 的 blob URL → 服务端 X-Revision。
// 用 src 作 key，undo/redo 只移动 Image 引用，不需要同步维护并行数组。
const _renderRevisions = new Map<string, string>()

/** 当前 render 对应的服务端 canonical revision（没有则 null）。 */
export function getRenderRevision(src: string | undefined | null) {
  if (!src) {
    return null
  }
  return _renderRevisions.get(src) ?? null
}

/**
 * revision 失效且本地只剩有损显示预览：此时重传 preview 字节会被服务端
 * 当成新源图，永久丢掉原分辨率，所以回退分支只能报错让用户重开图片。
 */
export function editSessionExpiredError() {
  return new Error(i18n.t("states.editSessionExpired"))
}

function forgetRenderRevision(src: string | undefined | null) {
  if (src) {
    _renderRevisions.delete(src)
  }
}

/**
 * 把撤销历史裁到像素预算内：renders 里每一项都是一张 ≤16Mi 的显示位图
 * （RGBA 4 字节/像素，即约 64MB），而这些像素不计入 JS 堆，DevTools 的
 * `performance.memory` 完全看不到。不封顶时同一张图连续 inpaint 30 次会留下
 * 约 2GB 的位图；超预算就从最老的开始丢，并同步丢掉对应的 lineGroups。
 *
 * 最新一张无论多大都保留（它是当前显示的那张）。丢掉的那些在这里一并归还
 * 位图和 blob URL，调用方拿到返回的数组直接写回 store 即可。
 */
function capRenderHistory(
  renders: DisplayImage[],
  lineGroups: LineGroup[]
): { renders: DisplayImage[]; lineGroups: LineGroup[] } {
  let pixels = 0
  let keepFrom = renders.length
  for (let i = renders.length - 1; i >= 0; i--) {
    const renderPixels = renders[i].width * renders[i].height
    if (
      i !== renders.length - 1 &&
      pixels + renderPixels > RENDER_HISTORY_MAX_PIXELS
    ) {
      break
    }
    pixels += renderPixels
    keepFrom = i
  }
  if (keepFrom === 0) {
    return { renders, lineGroups }
  }
  const dropped = renders.slice(0, keepFrom)
  for (const render of dropped) {
    releaseDisplayImage(render)
    if (render.src && render.src.startsWith("blob:")) {
      URL.revokeObjectURL(render.src)
      _activeBlobUrls.delete(render.src)
      forgetRenderRevision(render.src)
    }
  }
  return {
    renders: renders.slice(keepFrom),
    lineGroups: lineGroups.slice(dropped.length),
  }
}

import { toast } from "@/components/ui/use-toast"

type FileManagerState = {
  sortBy: SortBy
  sortOrder: SortOrder
  layout: "rows" | "masonry"
  searchText: string
  inputDirectory: string
  outputDirectory: string
}

type CropperState = {
  x: number
  y: number
  width: number
  height: number
}

export type Settings = {
  model: ModelInfo
  enableDownloadMask: boolean
  enableManualInpainting: boolean
  enableAutoExtractPrompt: boolean
  showCropper: boolean
  showExtender: boolean
  extenderDirection: ExtenderDirection

  // For LDM
  ldmSteps: number
  ldmSampler: LDMSampler

  // For ZITS
  zitsWireframe: boolean

  // For OpenCV2
  cv2Radius: number
  cv2Flag: CV2Flag

  // For Diffusion moel
  prompt: string
  negativePrompt: string
  seed: number
  seedFixed: boolean

  // For SD
  // D-17：sdMaskBlur 已删除（后端合成羽化固定为 COMPOSITE_MASK_BLUR），
  // 旧 persist 数据里残留的同名字段会被忽略
  sdStrength: number
  sdSteps: number
  sdGuidanceScale: number
  sdSampler: string
  sdMatchHistograms: boolean
  sdScale: number

  // Pix2Pix
  p2pImageGuidanceScale: number

  // ControlNet
  enableControlnet: boolean
  controlnetConditioningScale: number
  controlnetMethod: string

  // BrushNet
  enableBrushNet: boolean
  brushnetMethod: string
  brushnetConditioningScale: number

  enableLCMLora: boolean

  // PowerPaint
  enablePowerPaintV2: boolean
  powerpaintTask: PowerPaintTask

  // AdjustMask
  adjustMaskKernelSize: number

  // HD 策略：空串 = 跟随服务端配置（config.json 的 hd_strategy），
  // 非空则覆盖。空串比布尔量简单：请求直接发这个值，后端把空串落到默认。
  hdStrategy: string
}

type InteractiveSegState = {
  isInteractiveSeg: boolean
  tmpInteractiveSegMask: HTMLImageElement | null
  clicks: number[][]
}

type EditorState = {
  baseBrushSize: number
  brushSizeScale: number
  renders: DisplayImage[]
  lineGroups: LineGroup[]
  lastLineGroup: LineGroup
  curLineGroup: LineGroup

  // mask from interactive-seg or other segmentation models
  extraMasks: HTMLImageElement[]
  prevExtraMasks: HTMLImageElement[]

  temporaryMasks: HTMLImageElement[]
  // redo 相关
  redoRenders: DisplayImage[]
  redoCurLines: Line[]
  redoLineGroups: LineGroup[]
}

type AppState = {
  file: File | null
  mediaRef: MediaRef | null
  paintByExampleFile: File | null
  imageHeight: number
  imageWidth: number
  isInpainting: boolean
  isPluginRunning: boolean
  isAdjustingMask: boolean
  windowSize: Size
  editorState: EditorState
  disableShortCuts: boolean

  interactiveSegState: InteractiveSegState
  fileManagerState: FileManagerState

  cropperState: CropperState
  extenderState: CropperState
  isCropperExtenderResizing: boolean

  serverConfig: ServerConfig

  settings: Settings
}

type AppAction = {
  updateAppState: (newState: Partial<AppState>) => void
  setFile: (file: File, mediaRef?: MediaRef | null) => Promise<void>
  setIsInpainting: (newValue: boolean) => void
  getIsProcessing: () => boolean
  setBaseBrushSize: (newValue: number) => void
  decreaseBaseBrushSize: () => void
  increaseBaseBrushSize: () => void
  getBrushSize: () => number
  setImageSize: (width: number, height: number) => void

  isSD: () => boolean

  setCropperState: (newState: Partial<CropperState>) => void
  setExtenderState: (newState: Partial<CropperState>) => void

  setIsCropperExtenderResizing: (newValue: boolean) => void
  updateExtenderDirection: (newValue: ExtenderDirection) => void
  resetExtender: (width: number, height: number) => void
  updateExtenderByBuiltIn: (direction: ExtenderDirection, scale: number) => void

  setServerConfig: (newValue: ServerConfig) => void
  setSeed: (newValue: number) => void
  updateSettings: (newSettings: Partial<Settings>) => void

  // 互斥
  updateEnablePowerPaintV2: (newValue: boolean) => void
  updateEnableBrushNet: (newValue: boolean) => void
  updateEnableControlnet: (newValue: boolean) => void
  updateLCMLora: (newValue: boolean) => void

  setModel: (newModel: ModelInfo) => void
  updateFileManagerState: (newState: Partial<FileManagerState>) => void
  updateInteractiveSegState: (newState: Partial<InteractiveSegState>) => void
  resetInteractiveSegState: () => void
  handleInteractiveSegAccept: () => void
  handleFileManagerMaskSelect: (blob: Blob) => Promise<void>
  showPromptInput: () => boolean

  runInpainting: () => Promise<void>
  showPrevMask: () => Promise<void>
  hidePrevMask: () => void
  runRenderablePlugin: (
    genMask: boolean,
    pluginName: string,
    params?: PluginParams
  ) => Promise<void>

  // EditorState
  getCurrentTargetFile: () => Promise<File>
  updateEditorState: (newState: Partial<EditorState>) => void
  runMannually: () => boolean
  commitStroke: (stroke: Line) => void
  cleanCurLineGroup: () => void
  resetRedoState: () => void
  undo: () => void
  redo: () => void
  undoDisabled: () => boolean
  redoDisabled: () => boolean

  adjustMask: (operate: AdjustMaskOperate) => Promise<void>
  clearMask: () => void
}

// 笔刷步长按滑杆百分比分三档：0~20% 用滑杆方向键的 1，20~50% 为 4，50~100% 为 16。
// 档位取移动一步后（size ± 1）的值，40 与 100 这两个边界上连按 `]` 再按 `[` 能回到原值。
const getBrushSizeStep = (size: number, direction: 1 | -1) => {
  const target = size + direction
  if (target <= MAX_BRUSH_SIZE * 0.2) {
    return 1
  }
  if (target <= MAX_BRUSH_SIZE * 0.5) {
    return 4
  }
  return 16
}

const defaultValues: AppState = {
  file: null,
  mediaRef: null,
  paintByExampleFile: null,
  imageHeight: 0,
  imageWidth: 0,
  isInpainting: false,
  isPluginRunning: false,
  isAdjustingMask: false,
  disableShortCuts: false,

  windowSize: {
    height: 600,
    width: 800,
  },
  editorState: {
    baseBrushSize: DEFAULT_BRUSH_SIZE,
    brushSizeScale: 1,
    renders: [],
    extraMasks: [],
    prevExtraMasks: [],
    temporaryMasks: [],
    lineGroups: [],
    lastLineGroup: [],
    curLineGroup: [],
    redoRenders: [],
    redoCurLines: [],
    redoLineGroups: [],
  },

  interactiveSegState: {
    isInteractiveSeg: false,
    tmpInteractiveSegMask: null,
    clicks: [],
  },

  cropperState: {
    x: 0,
    y: 0,
    width: 512,
    height: 512,
  },
  extenderState: {
    x: 0,
    y: 0,
    width: 512,
    height: 512,
  },
  isCropperExtenderResizing: false,

  fileManagerState: {
    sortBy: SortBy.CTIME,
    sortOrder: SortOrder.DESCENDING,
    layout: "masonry",
    searchText: "",
    inputDirectory: "",
    outputDirectory: "",
  },
  serverConfig: {
    plugins: [],
    modelInfos: [],
    removeBGModel: "briaai/RMBG-1.4",
    removeBGModels: [],
    realesrganModel: "realesr-general-x4v3",
    realesrganModels: [],
    interactiveSegModel: "vit_b",
    interactiveSegModels: [],
    enableFileManager: false,
    enableAutoSaving: false,
    enableControlnet: false,
    controlnetMethod: "lllyasviel/control_v11p_sd15_canny",
    disableModelSwitch: false,
    isDesktop: false,
    samplers: ["DPM++ 2M SDE Karras"],
    hdStrategy: "Crop",
  },
  settings: {
    model: {
      name: "lama",
      path: "lama",
      model_type: "inpaint",
      support_controlnet: false,
      support_brushnet: false,
      support_strength: false,
      support_outpainting: false,
      support_powerpaint_v2: false,
      controlnets: [],
      brushnets: [],
      support_lcm_lora: false,
      is_single_file_diffusers: false,
      need_prompt: false,
    },
    showCropper: false,
    showExtender: false,
    extenderDirection: ExtenderDirection.xy,
    enableDownloadMask: false,
    enableManualInpainting: false,
    enableAutoExtractPrompt: true,
    ldmSteps: 30,
    ldmSampler: LDMSampler.ddim,
    zitsWireframe: true,
    cv2Radius: 5,
    cv2Flag: CV2Flag.INPAINT_NS,
    prompt: "",
    negativePrompt: DEFAULT_NEGATIVE_PROMPT,
    seed: 42,
    seedFixed: false,
    sdStrength: 1.0,
    sdSteps: 50,
    sdGuidanceScale: 7.5,
    sdSampler: "DPM++ 2M",
    sdMatchHistograms: false,
    sdScale: 1.0,
    p2pImageGuidanceScale: 1.5,
    enableControlnet: false,
    controlnetMethod: "lllyasviel/control_v11p_sd15_canny",
    controlnetConditioningScale: 0.4,
    enableBrushNet: false,
    brushnetMethod: "random_mask",
    brushnetConditioningScale: 1.0,
    enableLCMLora: false,
    enablePowerPaintV2: false,
    powerpaintTask: PowerPaintTask.text_guided,
    adjustMaskKernelSize: 12,
    hdStrategy: "",
  },
}

// FE-3/D-19：showPrevMask 里有 await（canvasToImage），鼠标快速进/出时旧请求
// 可能晚于 hidePrevMask 落地，把刚藏掉的预览又"变出来"。用递增序号让过期响应
// 自己作废，hide 与新的一次 show 都会把序号推走。
let prevMaskSeq = 0

// 显存不足触发自动回退时，后端会把提示塞进 server-config。App 首次拉取、
// Settings 里切模型后 refetch 都会走到 setServerConfig，这里记一条已弹过的，
// 免得同一条提示被反复刷屏；出现新内容（比如又回退到别的卡）仍然会再弹一次。
let shownDeviceNotice = ""

// persist 只认识当前形状的 key：旧版本残留（或手改过的 localStorage）里的
// 未知字段在这里丢掉，不让它们被原样展开进 state。persisted 为 null 时
// （storage 为空/被清掉）返回空对象，hydration 不再抛 TypeError。
function pickKnownKeys<T extends object>(
  value: unknown,
  defaults: T
): Partial<T> {
  if (!value || typeof value !== "object") {
    return {}
  }
  const source = value as Record<string, unknown>
  const result: Record<string, unknown> = {}
  for (const key of Object.keys(defaults)) {
    if (key in source) {
      result[key] = source[key]
    }
  }
  return result as Partial<T>
}

type PersistedState = {
  fileManagerState: Partial<FileManagerState>
  settings: Partial<Settings>
}

function normalizePersistedState(persisted: unknown): PersistedState {
  const state = (persisted ?? {}) as {
    fileManagerState?: unknown
    settings?: unknown
  }
  const settings = pickKnownKeys(state.settings, defaultValues.settings)
  // model 是运行时由服务端返回，不应持久化
  delete settings.model
  return {
    fileManagerState: pickKnownKeys(
      state.fileManagerState,
      defaultValues.fileManagerState
    ),
    settings,
  }
}

export const useStore = createWithEqualityFn<AppState & AppAction>()(
  persist(
    immer((set, get) => ({
      ...defaultValues,

      showPrevMask: async () => {
        if (get().settings.showExtender) {
          return
        }
        const { lastLineGroup, curLineGroup, prevExtraMasks, extraMasks } =
          get().editorState
        if (curLineGroup.length !== 0 || extraMasks.length !== 0) {
          return
        }
        const { imageWidth, imageHeight } = get()
        const file = get().file
        const seq = ++prevMaskSeq
        // 刚切过图、新图还没 onload：setFile 把尺寸归零了，此时用旧图尺寸算预览
        // 正是 setFile 里那条「新 file 但旧尺寸」的窗口期，直接跳过。
        if (imageWidth === 0 || imageHeight === 0 || !file) {
          return
        }

        // 只用于屏幕预览，按 4Mi 显示上限生成；全分辨率画布 + toBlob 在
        // WebKit 上 30MP 要 1.6s，悬停一次就冻一下。
        const maskCanvas = generateMaskPreview(
          imageWidth,
          imageHeight,
          [lastLineGroup],
          prevExtraMasks,
          BRUSH_COLOR
        )
        try {
          const maskImage = await canvasToImage(maskCanvas)
          // 过期响应丢弃：期间发生过 hidePrevMask / 新一次 showPrevMask / 切图
          // （切图会把 editorState 连同 temporaryMasks 一起重置，再 push 就是
          // 用旧图尺寸算出来的预览）
          if (seq !== prevMaskSeq || get().file !== file) {
            return
          }
          set((state) => {
            state.editorState.temporaryMasks.push(castDraft(maskImage))
          })
        } catch (e) {
          console.error(e)
          return
        }
      },
      hidePrevMask: () => {
        // 作废在途的 showPrevMask（FE-3/D-19）
        prevMaskSeq++
        set((state) => {
          state.editorState.temporaryMasks = []
        })
      },

      getCurrentTargetFile: async (): Promise<File> => {
        const file = get().file! // 一定是在 file 加载了以后才可能调用这个函数
        const renders = get().editorState.renders

        let targetFile = file
        if (renders.length > 0) {
          const lastRender = renders[renders.length - 1]
          const revision = getRenderRevision(lastRender.src)
          if (revision) {
            // 插件/交互分割要处理 canonical 像素，不能拿 /inpaint 的显示预览
            //（有损、可能已缩到 16Mi）当输入。
            const { blob, mimeType } = await exportImage(revision, () => {
              if (lastRender.preview) {
                throw editSessionExpiredError()
              }
              return srcToFile(lastRender.src, file.name, file.type)
            })
            targetFile = new File([blob], file.name, { type: mimeType })
          } else {
            targetFile = await srcToFile(lastRender.src, file.name, file.type)
          }
        }
        return targetFile
      },

      runInpainting: async () => {
        const {
          isInpainting,
          file,
          paintByExampleFile,
          imageWidth,
          imageHeight,
          settings,
          cropperState,
          extenderState,
        } = get()
        if (isInpainting || file === null) {
          return
        }
        if (
          get().settings.model.support_outpainting &&
          settings.showExtender &&
          extenderState.x === 0 &&
          extenderState.y === 0 &&
          extenderState.height === imageHeight &&
          extenderState.width === imageWidth
        ) {
          // 扩展框还和原图完全重合时服务端没有可扩的区域，点了 Run 只会静默
          // 什么都不发生；明确提示用户先拖动扩展框。
          toast({
            variant: "destructive",
            description: i18n.t("states.extenderSameAsImage"),
          })
          return
        }

        const {
          lastLineGroup,
          curLineGroup,
          lineGroups,
          renders,
          prevExtraMasks,
          extraMasks,
        } = get().editorState

        const useLastLineGroup =
          curLineGroup.length === 0 &&
          extraMasks.length === 0 &&
          !settings.showExtender

        // useLastLineGroup 的影响
        // 1. 使用上一次的 mask
        // 2. 结果替换当前 render
        let maskImages: HTMLImageElement[] = []
        let maskLineGroup: LineGroup = []
        if (useLastLineGroup === true) {
          maskLineGroup = lastLineGroup
          maskImages = prevExtraMasks
        } else {
          maskLineGroup = curLineGroup
          maskImages = extraMasks
        }

        // extraMasks（交互分割 / 插件 / 调整掩膜）走 PNG 分支，笔迹可能为空：
        // 只按 maskLineGroup 判断会把这类掩膜误判成「还没画」。
        if (
          maskLineGroup.length === 0 &&
          maskImages.length === 0 &&
          !settings.showExtender
        ) {
          toast({
            variant: "destructive",
            description: i18n.t("states.pleaseDrawMask"),
          })
          return
        }

        const newLineGroups = [...lineGroups, maskLineGroup]

        set((state) => {
          state.isInpainting = true
        })

        // FE-1/D-11：isInpainting 是全局标志，从 set(true) 到结束必须由 finally 兜底。
        // 此前 srcToFile/generateMask 等 await 在 try 之外，一旦 reject 就会
        // 永久停在 true（按钮一直转圈，且后续请求被 isInpainting 守卫挡死）。
        try {
          // 有 revision 的 render 不再把它的（有损）字节当下一轮输入；
          // 服务端直接在 canonical 像素上继续编辑。没有 revision 的 render
          //（插件产物 / 老结果）才回退到字节上传。
          let targetRender: DisplayImage | null = null
          if (useLastLineGroup === true) {
            // renders.length == 1 还是用原来的
            if (renders.length > 1) {
              targetRender = renders[renders.length - 2]
            }
          } else if (renders.length > 0) {
            targetRender = renders[renders.length - 1]
          }

          let targetFile: File | null = file
          let mediaRef: MediaRef | null = null
          const revision = getRenderRevision(targetRender?.src)
          if (targetRender && !revision) {
            targetFile = await srcToFile(
              targetRender.src,
              file.name,
              file.type
            )
          } else if (!targetRender) {
            // 第一次编辑仍是最初打开的那张图：FileManager 来源可以直接让
            // 服务端读盘；普通上传的 mediaRef 为 null，沿用文件上传。
            mediaRef = get().mediaRef
          }

          // 没有 extraMasks（交互分割/插件/调整掩膜）时只传矢量笔迹：
          // 服务端按原图尺寸栅格化，省掉整图 canvas + PNG 编码。
          const strokes =
            maskImages.length === 0
              ? lineGroupToMaskStrokes(maskLineGroup)
              : null
          let maskBlob: Blob | null = null
          if (strokes === null) {
            const maskCanvas = generateMask(
              imageWidth,
              imageHeight,
              [maskLineGroup],
              maskImages,
              BRUSH_COLOR
            )
            maskBlob = await canvasToBlob(maskCanvas, "image/png")
          }
          if (useLastLineGroup) {
            // 临时掩膜只用于显示，按 4Mi 上限生成（与 showPrevMask 一致）
            const temporaryMask = await canvasToImage(
              generateMaskPreview(
                imageWidth,
                imageHeight,
                [maskLineGroup],
                maskImages,
                BRUSH_COLOR
              )
            )
            set((state) => {
              state.editorState.temporaryMasks = castDraft([temporaryMask])
            })
          }

          try {
            const request = (
              img: File | null,
              rev: string | null,
              media: MediaRef | null = null
            ) =>
              inpaint(
                img,
                settings,
                cropperState,
                extenderState,
                maskBlob,
                strokes,
                paintByExampleFile,
                rev,
                media
              )
            let res
            try {
              res = await request(
                revision ? null : targetFile,
                revision,
                mediaRef
              )
            } catch (e) {
              // revision 失效（逐出/重启/切图）→ 回传当前 render 字节重试。
              // 这是唯一允许的回退分支，首次导入也走这里；本地只剩有损预览时
              // 重传会把预览当新源图（永久降分辨率），只能报错。
              if (revision && httpStatus(e) === 410) {
                if (targetRender?.preview) {
                  throw editSessionExpiredError()
                }
                const fallback = targetRender
                  ? await srcToFile(targetRender.src, file.name, file.type)
                  : file
                res = await request(fallback, null)
              } else {
                throw e
              }
            }

            const {
              blob,
              seed,
              revision: newRevision,
              width,
              height,
              patch,
            } = res
            if (seed) {
              get().setSeed(parseInt(seed, 10))
            }
            const blobUrl = URL.createObjectURL(blob)
            _activeBlobUrls.add(blobUrl)
            if (newRevision) {
              _renderRevisions.set(blobUrl, newRevision)
            }
            // 响应可能是 ≤16Mi 的显示预览（有 revision 时），逻辑尺寸以响应头
            // 为准；解码也按显示位图尺寸做，别先落一张全分辨率位图。
            //
            // `patch` 非空时响应字节只是上一帧某个矩形的新内容（服务端会在
            // 「revision 命中 + 画布尺寸不变 + 不透明 1:1」时才这么做），叠到
            // 请求时的那一帧上就是新的一整帧。叠不了就报错而不是画一张错位的图：
            // 服务端只在这三个前提成立时回 patch，尺寸不一致说明客户端状态已被
            // 别的路径改过。
            if (patch && !targetRender) {
              // 服务端只在请求带 revision 时回 patch，而 revision 只能来自
              // targetRender：走到这里说明两边画像已经不一致，宁可报错也不能把
              // 一块补丁当整帧解出来。
              throw new Error("received an image patch without a base frame")
            }
            const newRender = patch
              ? await compositeImagePatch(
                  targetRender!,
                  blobUrl,
                  blob,
                  patch,
                  width && height ? { width, height } : null
                )
              : await createDisplayImage(
                  blobUrl,
                  blob,
                  width && height ? { width, height } : null
                )
            newRender.preview = res.preview === true
            // 若期间用户切换了图片，丢弃过期结果，避免污染新图片的编辑器状态
            // （否则会出现新图片上显示旧图渲染结果 / 画布尺寸错乱等"画笔消失"现象）
            // 撤销/重做同样会让 renders/lineGroups/curLineGroup 换成新数组：这份
            // 响应是基于请求前的快照算出来的，再写回去会把刚撤销的一步重新盖回来。
            if (
              get().file !== file ||
              get().editorState.renders !== renders ||
              get().editorState.lineGroups !== lineGroups ||
              get().editorState.curLineGroup !== curLineGroup
            ) {
              URL.revokeObjectURL(blobUrl)
              _activeBlobUrls.delete(blobUrl)
              forgetRenderRevision(blobUrl)
              return
            }
            // 位图预算封顶：超了就从最老的 render 开始丢（连同位图/URL）。
            const capped = capRenderHistory(
              [...renders, newRender],
              newLineGroups
            )
            get().setImageSize(
              newRender.logicalWidth,
              newRender.logicalHeight
            )
            get().updateEditorState({
              renders: capped.renders,
              lineGroups: capped.lineGroups,
              lastLineGroup: maskLineGroup,
              curLineGroup: [],
              extraMasks: [],
              prevExtraMasks: maskImages,
            })
          } catch (e) {
            toast({
              variant: "destructive",
              description: getErrorMessage(e),
            })
          }

          if (get().file !== file) {
            return
          }
          get().resetRedoState()
        } finally {
          // 只在图片没切换时复位：切图路径由 setFile 复位（见 setFile 内的
          // isInpainting/isPluginRunning/isAdjustingMask），
          // 而且此刻复位会误清掉新一次请求刚 set 上的标志（旧请求晚到的 finally）
          if (get().file === file) {
            set((state) => {
              state.isInpainting = false
              state.editorState.temporaryMasks = []
            })
          }
        }
      },

      runRenderablePlugin: async (
        genMask: boolean,
        pluginName: string,
        params: PluginParams = { upscale: 1 }
      ) => {
        const file = get().file
        const { renders, lineGroups } = get().editorState
        set((state) => {
          state.isPluginRunning = true
        })

        try {
          const start = new Date()
          const targetFile = await get().getCurrentTargetFile()
          const res = await runPlugin(
            genMask,
            pluginName,
            targetFile,
            params.upscale
          )
          const { blob } = res

          if (!genMask) {
            const blobUrl = URL.createObjectURL(blob)
            _activeBlobUrls.add(blobUrl)
            // 插件产物（放大/抠图）没有预览响应，但仍可按显示尺寸解码；
            // 逻辑尺寸从图片头解析。
            const newRender = await createDisplayImage(blobUrl, blob)
            if (get().file !== file) {
              URL.revokeObjectURL(blobUrl)
              _activeBlobUrls.delete(blobUrl)
              forgetRenderRevision(blobUrl)
              return
            }
            get().setImageSize(
              newRender.logicalWidth,
              newRender.logicalHeight
            )
            const capped = capRenderHistory(
              [...renders, newRender],
              [...lineGroups, []]
            )
            get().updateEditorState({
              renders: capped.renders,
              lineGroups: capped.lineGroups,
            })
          } else {
            const blobUrl = URL.createObjectURL(blob)
            const newMask = new Image()
            await loadImage(newMask, blobUrl)
            URL.revokeObjectURL(blobUrl)
            if (get().file !== file) {
              return
            }
            set((state) => {
              state.editorState.extraMasks.push(castDraft(newMask))
            })
          }
          const end = new Date()
          const time = end.getTime() - start.getTime()
          toast({
            description: i18n.t("states.runPluginSuccess", {
              plugin: pluginName,
              time: time / 1000,
            }),
          })
        } catch (e) {
          toast({
            variant: "destructive",
            description: getErrorMessage(e),
          })
        } finally {
          // FE-1/D-11：isPluginRunning 同样必须无条件兜底，否则图片切换/异常
          // 之后会一直卡在 true（编辑器所有交互被 isPluginRunning 守卫挡死）。
          // 切图路径由 setFile 复位，且此时复位会误清新一次请求的标志。
          if (get().file === file) {
            set((state) => {
              state.isPluginRunning = false
            })
          }
        }
      },

      // Edirot State //
      updateEditorState: (newState: Partial<EditorState>) => {
        set((state) => {
          state.editorState = castDraft({ ...state.editorState, ...newState })
        })
      },

      cleanCurLineGroup: () => {
        get().updateEditorState({ curLineGroup: [] })
      },

      commitStroke: (stroke: Line) => {
        set((state) => {
          state.editorState.curLineGroup.push(castDraft(stroke))
        })
      },

      runMannually: (): boolean => {
        const state = get()
        return (
          state.settings.enableManualInpainting ||
          state.settings.model.model_type !== MODEL_TYPE_INPAINT
        )
      },

      getIsProcessing: (): boolean => {
        return (
          get().isInpainting || get().isPluginRunning || get().isAdjustingMask
        )
      },

      isSD: (): boolean => {
        return get().settings.model.model_type !== MODEL_TYPE_INPAINT
      },

      // undo/redo

      undoDisabled: (): boolean => {
        const editorState = get().editorState
        if (editorState.renders.length > 0) {
          return false
        }
        if (get().runMannually()) {
          if (editorState.curLineGroup.length === 0) {
            return true
          }
        } else if (editorState.renders.length === 0) {
          return true
        }
        return false
      },

      undo: () => {
        if (
          get().runMannually() &&
          get().editorState.curLineGroup.length !== 0
        ) {
          // undoStroke
          set((state) => {
            const editorState = state.editorState
            if (editorState.curLineGroup.length === 0) {
              return
            }
            editorState.lastLineGroup = []
            const lastLine = editorState.curLineGroup.pop()!
            editorState.redoCurLines.push(lastLine)
          })
        } else {
          set((state) => {
            const editorState = state.editorState
            if (
              editorState.renders.length === 0 ||
              editorState.lineGroups.length === 0
            ) {
              return
            }
            const lastLineGroup = editorState.lineGroups.pop()!
            editorState.redoLineGroups.push(lastLineGroup)
            editorState.redoCurLines = []
            editorState.curLineGroup = []

            const lastRender = editorState.renders.pop()!
            editorState.redoRenders.push(lastRender)
          })
        }
      },

      redoDisabled: (): boolean => {
        const editorState = get().editorState
        if (editorState.redoRenders.length > 0) {
          return false
        }
        if (get().runMannually()) {
          if (editorState.redoCurLines.length === 0) {
            return true
          }
        } else if (editorState.redoRenders.length === 0) {
          return true
        }
        return false
      },

      redo: () => {
        if (
          get().runMannually() &&
          get().editorState.redoCurLines.length !== 0
        ) {
          set((state) => {
            const editorState = state.editorState
            if (editorState.redoCurLines.length === 0) {
              return
            }
            const line = editorState.redoCurLines.pop()!
            editorState.curLineGroup.push(line)
          })
        } else {
          set((state) => {
            const editorState = state.editorState
            if (
              editorState.redoRenders.length === 0 ||
              editorState.redoLineGroups.length === 0
            ) {
              return
            }
            const lastLineGroup = editorState.redoLineGroups.pop()!
            editorState.lineGroups.push(lastLineGroup)
            editorState.curLineGroup = []

            const lastRender = editorState.redoRenders.pop()!
            editorState.renders.push(lastRender)
          })
        }
      },

      resetRedoState: () => {
        // 只回收「即将被丢弃的 redo 栈」所持有的 blob URL。
        // 之前会遍历 _activeBlobUrls 全部 revoke，其中包含 renders（当前显示
        // 的结果、undo 历史）以及刚刚 runInpainting 生成的最新结果 URL，
        // 导致 renders[last].src 变成已失效的 blob URL，
        // 下载产物时浏览器报网络错误 / 下载被取消。
        const staleUrls = get().editorState.redoRenders
          .map((render) => render.src)
          .filter((url): url is string => !!url && url.startsWith("blob:"))
        // redo 栈丢弃后这些结果不会再显示（新 render 会把它顶掉），位图可归还。
        const droppedRenders = get().editorState.redoRenders
        set((state) => {
          state.editorState.redoCurLines = []
          state.editorState.redoLineGroups = []
          state.editorState.redoRenders = []
        })
        for (const render of droppedRenders) {
          releaseDisplayImage(render)
        }
        for (const url of staleUrls) {
          if (_activeBlobUrls.has(url)) {
            URL.revokeObjectURL(url)
            _activeBlobUrls.delete(url)
            forgetRenderRevision(url)
          }
        }
      },

      //****//

      updateAppState: (newState: Partial<AppState>) => {
        set(() => newState)
      },

      getBrushSize: (): number => {
        return (
          get().editorState.baseBrushSize * get().editorState.brushSizeScale
        )
      },

      showPromptInput: (): boolean => {
        const model = get().settings.model
        return (
          model.model_type !== MODEL_TYPE_INPAINT &&
          model.name !== PAINT_BY_EXAMPLE
        )
      },

      setServerConfig: (newValue: ServerConfig) => {
        set((state) => {
          state.serverConfig = newValue
          state.settings.enableControlnet = newValue.enableControlnet
          state.settings.controlnetMethod = newValue.controlnetMethod
        })
        const notice = newValue.deviceNotice?.trim()
        if (notice && notice !== shownDeviceNotice) {
          shownDeviceNotice = notice
          toast({
            variant: "destructive",
            description: notice,
          })
        }
      },

      updateSettings: (newSettings: Partial<Settings>) => {
        set((state) => {
          state.settings = {
            ...state.settings,
            ...newSettings,
          }
        })
      },

      updateEnablePowerPaintV2: (newValue: boolean) => {
        get().updateSettings({ enablePowerPaintV2: newValue })
        if (newValue) {
          get().updateSettings({
            enableBrushNet: false,
            enableControlnet: false,
            enableLCMLora: false,
          })
        }
      },

      updateEnableBrushNet: (newValue: boolean) => {
        get().updateSettings({ enableBrushNet: newValue })
        if (newValue) {
          get().updateSettings({
            enablePowerPaintV2: false,
            enableControlnet: false,
            enableLCMLora: false,
          })
        }
      },

      updateEnableControlnet(newValue) {
        get().updateSettings({ enableControlnet: newValue })
        if (newValue) {
          get().updateSettings({
            enablePowerPaintV2: false,
            enableBrushNet: false,
          })
        }
      },

      updateLCMLora(newValue) {
        get().updateSettings({ enableLCMLora: newValue })
        if (newValue) {
          get().updateSettings({
            enablePowerPaintV2: false,
            enableBrushNet: false,
          })
        }
      },

      setModel: (newModel: ModelInfo) => {
        set((state) => {
          state.settings.model = newModel

          if (
            newModel.support_controlnet &&
            !newModel.controlnets.includes(state.settings.controlnetMethod)
          ) {
            state.settings.controlnetMethod = newModel.controlnets[0]
          }
        })
      },

      updateFileManagerState: (newState: Partial<FileManagerState>) => {
        set((state) => {
          state.fileManagerState = {
            ...state.fileManagerState,
            ...newState,
          }
        })
      },

      updateInteractiveSegState: (newState: Partial<InteractiveSegState>) => {
        set((state) => {
          return {
            ...state,
            interactiveSegState: {
              ...state.interactiveSegState,
              ...newState,
            },
          }
        })
      },

      resetInteractiveSegState: () => {
        get().updateInteractiveSegState(defaultValues.interactiveSegState)
      },

      handleInteractiveSegAccept: () => {
        set((state) => {
          if (state.interactiveSegState.tmpInteractiveSegMask) {
            state.editorState.extraMasks.push(
              castDraft(state.interactiveSegState.tmpInteractiveSegMask)
            )
          }
          state.interactiveSegState = castDraft({
            ...defaultValues.interactiveSegState,
          })
        })
      },

      handleFileManagerMaskSelect: async (blob: Blob) => {
        const newMask = new Image()
        const url = URL.createObjectURL(blob)
        _activeBlobUrls.add(url)
        await loadImage(newMask, url)
        // 不能在这里立刻 revoke：extraMasks 之后还要被 generateMask 重新绘制
        // 到画布上，URL 失效会导致掩膜（及掩膜下载）失败。改为登记到
        // _activeBlobUrls，随 setFile 统一回收。
        set((state) => {
          state.editorState.extraMasks.push(castDraft(newMask))
        })
        get().runInpainting()
      },

      setIsInpainting: (newValue: boolean) =>
        set((state) => {
          state.isInpainting = newValue
        }),

      setFile: async (file: File, mediaRef?: MediaRef | null) => {
        // 三步的顺序是有意的，别调换：
        //
        // 1) 先在同一 tick 里把「新图 + 所有由上一张图派生的状态」一起落下去。
        //    此前 imageWidth/imageHeight、extenderState、isCropperExtenderResizing
        //    都留在上一张图的值上，直到新图 onload 后 Editor 才 setImageSize，
        //    这中间 store 里是「新 file 但旧尺寸」：showPrevMask 会拿旧尺寸去
        //    generateMask（它的过期判断只比 file，挡不住这个），掩膜画布尺寸
        //    也还是旧图的。顺带把拖拽进行中的 isCropperExtenderResizing 兜底，
        //    否则拖到一半切图会永久卡在 true。
        // 2) 再回收旧 blob URL：此时 store 里已经没有指向它们的状态了，
        //    不会出现「活状态 + 已失效 URL」的中间态。
        // 3) 最后才把 prompt 抽取丢到后台。gen-info 要把整张图上传一次
        //    （实测 230~290ms），绝不能挡在「打开图片」前面；晚到的结果只在
        //    图片没被切走时才写回。
        const staleRenders = [
          ...get().editorState.renders,
          ...get().editorState.redoRenders,
        ]
        set((state) => {
          state.file = file
          // 普通上传/拖拽没有 mediaRef，必须清掉上一张图的 FileManager 引用，
          // 否则第一次编辑会去读上一张图。
          state.mediaRef = mediaRef ?? null
          state.imageWidth = 0
          state.imageHeight = 0
          state.isInpainting = false
          state.isPluginRunning = false
          state.isAdjustingMask = false
          state.isCropperExtenderResizing = false
          state.interactiveSegState = castDraft(
            defaultValues.interactiveSegState
          )
          state.editorState = castDraft(defaultValues.editorState)
          state.cropperState = defaultValues.cropperState
          state.extenderState = defaultValues.extenderState
        })
        // editorState 已被重置，旧结果不会再被绘制；归还它们的位图存储
        // （每张最多 16Mi 像素 ≈64MB，不还的话切图一次就泄漏一张）。
        for (const render of staleRenders) {
          releaseDisplayImage(render)
        }
        for (const url of _activeBlobUrls) {
          URL.revokeObjectURL(url)
        }
        _activeBlobUrls.clear()
        _renderRevisions.clear()

        if (get().settings.enableAutoExtractPrompt) {
          // FileManager 来源同样让服务端按 tab+filename 读盘，避免为了抽取
          // prompt 再把整张原图上传一次。
          getGenInfo(mediaRef ? null : file, mediaRef ?? null)
            .then((res) => {
              if (get().file !== file) {
                return
              }
              set((state) => {
                if (res.prompt) {
                  state.settings.prompt = res.prompt
                }
                if (res.negative_prompt) {
                  state.settings.negativePrompt = res.negative_prompt
                }
              })
            })
            .catch((e) => {
              if (get().file !== file) {
                return
              }
              toast({
                variant: "destructive",
                description: getErrorMessage(e),
              })
            })
        }
      },

      setBaseBrushSize: (newValue: number) =>
        set((state) => {
          state.editorState.baseBrushSize = newValue
        }),

      decreaseBaseBrushSize: () => {
        const baseBrushSize = get().editorState.baseBrushSize
        const newBrushSize = Math.max(
          baseBrushSize - getBrushSizeStep(baseBrushSize, -1),
          MIN_BRUSH_SIZE
        )
        get().setBaseBrushSize(newBrushSize)
      },

      increaseBaseBrushSize: () => {
        const baseBrushSize = get().editorState.baseBrushSize
        const newBrushSize = Math.min(
          baseBrushSize + getBrushSizeStep(baseBrushSize, 1),
          MAX_BRUSH_SIZE
        )
        get().setBaseBrushSize(newBrushSize)
      },

      setImageSize: (width: number, height: number) => {
        // 根据图片尺寸调整 brushSize 的 scale
        set((state) => {
          state.imageWidth = width
          state.imageHeight = height
          state.editorState.brushSizeScale =
            Math.max(Math.min(width, height), 512) / 512
        })
        get().resetExtender(width, height)
      },

      setCropperState: (newState: Partial<CropperState>) =>
        set((state) => {
          state.cropperState = { ...state.cropperState, ...newState }
        }),

      setExtenderState: (newState: Partial<CropperState>) =>
        set((state) => {
          state.extenderState = { ...state.extenderState, ...newState }
        }),

      setIsCropperExtenderResizing: (newValue: boolean) =>
        set((state) => {
          state.isCropperExtenderResizing = newValue
        }),

      updateExtenderDirection: (newValue: ExtenderDirection) => {
        set((state) => {
          state.settings.extenderDirection = newValue
          state.extenderState.x = 0
          state.extenderState.y = 0
          state.extenderState.width = state.imageWidth
          state.extenderState.height = state.imageHeight
        })
        get().updateExtenderByBuiltIn(newValue, 1.5)
      },

      updateExtenderByBuiltIn: (
        direction: ExtenderDirection,
        scale: number
      ) => {
        const newExtenderState = { ...defaultValues.extenderState }
        let { x, y, width, height } = newExtenderState
        const { imageWidth, imageHeight } = get()
        width = imageWidth
        height = imageHeight

        switch (direction) {
          case ExtenderDirection.x:
            x = -Math.ceil((imageWidth * (scale - 1)) / 2)
            width = Math.ceil(imageWidth * scale)
            break
          case ExtenderDirection.y:
            y = -Math.ceil((imageHeight * (scale - 1)) / 2)
            height = Math.ceil(imageHeight * scale)
            break
          case ExtenderDirection.xy:
            x = -Math.ceil((imageWidth * (scale - 1)) / 2)
            y = -Math.ceil((imageHeight * (scale - 1)) / 2)
            width = Math.ceil(imageWidth * scale)
            height = Math.ceil(imageHeight * scale)
            break
          default:
            break
        }

        set((state) => {
          state.extenderState.x = x
          state.extenderState.y = y
          state.extenderState.width = width
          state.extenderState.height = height
        })
      },

      resetExtender: (width: number, height: number) => {
        set((state) => {
          state.extenderState.x = 0
          state.extenderState.y = 0
          state.extenderState.width = width
          state.extenderState.height = height
        })
      },

      setSeed: (newValue: number) =>
        set((state) => {
          state.settings.seed = newValue
        }),

      adjustMask: async (operate: AdjustMaskOperate) => {
        const file = get().file
        const { imageWidth, imageHeight } = get()
        const { curLineGroup, extraMasks } = get().editorState
        const { adjustMaskKernelSize } = get().settings
        if (curLineGroup.length === 0 && extraMasks.length === 0) {
          return
        }

        set((state) => {
          state.isAdjustingMask = true
        })

        // FE-1/D-11：这一段此前完全在 try 之外 —— postAdjustMask 一旦 reject
        // （网络/422），isAdjustingMask 就永久停在 true，用户既看不到错误提示，
        // 后续 adjustMask 也会被 isAdjustingMask 守卫挡死。
        try {
          const maskCanvas = generateMask(
            imageWidth,
            imageHeight,
            [curLineGroup],
            extraMasks,
            BRUSH_COLOR
          )
          const maskBlob = await canvasToBlob(maskCanvas, "image/png")
          const newMaskBlob = await postAdjustMask(
            maskBlob,
            operate,
            adjustMaskKernelSize
          )
          const newMask = await blobToImage(newMaskBlob)
          if (get().file !== file) {
            return
          }

          // TODO: currently ignore stroke undo/redo
          set((state) => {
            state.editorState.extraMasks = [castDraft(newMask)]
            state.editorState.curLineGroup = []
          })
        } catch (e) {
          toast({
            variant: "destructive",
            description: getErrorMessage(e),
          })
        } finally {
          // 切图路径由 setFile 复位，此处不复位以免误清
          // 新一次请求的标志
          if (get().file === file) {
            set((state) => {
              state.isAdjustingMask = false
            })
          }
        }
      },
      clearMask: () => {
        set((state) => {
          state.editorState.extraMasks = []
          state.editorState.curLineGroup = []
          // lastLineGroup/prevExtraMasks 是上一轮 Run 的掩膜快照，留着会让下一次
          // Run 走 useLastLineGroup 分支重跑那张旧掩膜。
          state.editorState.lastLineGroup = []
          state.editorState.prevExtraMasks = []
        })
      },
    })),
    {
      name: "ZUSTAND_STATE", // name of the item in the storage (must be unique)
      version: 2,
      partialize: (state) => ({
        fileManagerState: state.fileManagerState,
        settings: Object.fromEntries(
          Object.entries(state.settings).filter(([key]) => key !== "model")
        ),
      }),
      merge: (persisted, current) => {
        const persistedState = normalizePersistedState(persisted)
        return {
          ...current,
          fileManagerState: {
            ...current.fileManagerState,
            ...persistedState.fileManagerState,
          },
          settings: {
            ...current.settings,
            ...persistedState.settings,
            // model 是运行时由服务端返回，不应持久化
            model: current.settings.model,
          },
        }
      },
      // 版本升级时把旧形状归一化成当前形状（未知 key 丢弃，缺失 key 用
      // defaultValues 补齐），而不是把旧对象原样展开。
      migrate: (persistedState) => {
        const persisted = normalizePersistedState(persistedState)
        return {
          fileManagerState: {
            ...defaultValues.fileManagerState,
            ...persisted.fileManagerState,
          },
          settings: {
            ...defaultValues.settings,
            ...persisted.settings,
          },
        }
      },
    }
  ),
  shallow
)
