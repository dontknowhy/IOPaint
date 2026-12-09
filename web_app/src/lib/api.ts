import { AxiosError, AxiosResponse } from "axios"
import axios from "axios"
import i18n from "./i18n"
import {
  Filename,
  GenInfo,
  MaskStroke,
  MediaRef,
  ModelInfo,
  PowerPaintTask,
  Rect,
  ServerConfig,
} from "@/lib/types"
import { Settings } from "@/lib/states"
import { buildDownloadName, convertToBase64 } from "@/lib/utils"
import {
  HD_STRATEGY,
  HD_STRATEGY_CROP_MARGIN,
  HD_STRATEGY_CROP_TRIGGER_SIZE,
  HD_STRATEGY_RESIZE_LIMIT,
} from "@/lib/const"

export const API_ENDPOINT = import.meta.env.DEV
  ? import.meta.env.VITE_BACKEND + "/api/v1"
  : "/api/v1"

const api = axios.create({
  baseURL: API_ENDPOINT,
})

/**
 * 把服务端的 `detail` 拍平成一行可读文本（CONS-2/D-13）。
 * FastAPI 的 422 校验错误形如 `[{loc: ["body","sd_steps"], msg, type}]`，
 * 直接插值会变成 `[object Object],[object Object]`。
 */
function formatDetail(detail: unknown): string {
  if (typeof detail === "string") {
    return detail
  }
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (item && typeof item === "object") {
          const { loc, msg } = item as { loc?: unknown; msg?: unknown }
          const path = Array.isArray(loc)
            ? loc.map((it) => String(it)).join(".")
            : String(loc ?? "")
          if (msg) {
            return path ? `${path}: ${msg}` : String(msg)
          }
        }
        return JSON.stringify(item)
      })
      .filter(Boolean)
      .join("; ")
  }
  if (detail && typeof detail === "object") {
    return JSON.stringify(detail)
  }
  return ""
}

api.interceptors.response.use(
  (res) => res,
  async (error: AxiosError) => {
    let detail = ""
    try {
      const data = error.response?.data
      if (data instanceof Blob) {
        const body = JSON.parse(await data.text()) as {
          errors?: unknown
          detail?: unknown
        }
        detail = formatDetail(body.errors) || formatDetail(body.detail)
      } else if (data && typeof data === "object") {
        const body = data as { errors?: unknown; detail?: unknown }
        detail = formatDetail(body.errors) || formatDetail(body.detail)
      } else if (typeof data === "string") {
        detail = data
      }
    } catch {
      // ignore parsing errors, fall back to the axios error message
    }
    throw Object.assign(new Error(
      `${detail || error.message}\n${i18n.t("api.screenshotHint")}`
    ), { status: error.response?.status })
  }
)

/** HTTP status carried by errors thrown by the response interceptor. */
export function httpStatus(error: unknown): number | undefined {
  return (error as { status?: number } | null)?.status
}

export interface InpaintResponse {
  blob: Blob
  seed?: string
  revision?: string
  /** 逻辑尺寸（crop/extender 之后的全分辨率），预览响应里是必填。 */
  width?: number
  height?: number
  /** 响应字节是显示预览（`X-Image-Preview: 1`），canonical 像素只在 revision 里。 */
  preview: boolean
  /** 响应字节只是画布上一块矩形（`X-Image-Patch: x,y,w,h`）；否则整帧。 */
  patch: Rect | null
}

function headerInt(value: unknown): number | undefined {
  if (typeof value !== "string" && typeof value !== "number") {
    return undefined
  }
  const parsed = Number(value)
  return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined
}

/** `X-Image-Patch: x,y,w,h` → Rect；缺字段或非法值一律当整帧（返回 null）。 */
function headerPatch(value: unknown): Rect | null {
  if (typeof value !== "string") {
    return null
  }
  const parts = value.split(",")
  if (parts.length !== 4) {
    return null
  }
  const [x, y, w, h] = parts.map((part) => Number(part))
  if (
    ![x, y, w, h].every((n) => Number.isFinite(n) && n >= 0) ||
    w === 0 ||
    h === 0
  ) {
    return null
  }
  return { x, y, width: w, height: h }
}

export default async function inpaint(
  imageFile: File | null,
  settings: Settings,
  croperRect: Rect,
  extenderState: Rect,
  mask: File | Blob | null,
  maskStrokes: MaskStroke[] | null = null,
  paintByExampleImage: File | null = null,
  revision: string | null = null,
  mediaRef: MediaRef | null = null
): Promise<InpaintResponse> {
  // 图片/掩膜作为 multipart 文件部件上传：省掉浏览器侧的 base64 编码和
  // 33% 的请求体膨胀，服务端拿到的就是原始字节。
  const form = new FormData()
  // revision 命中时服务端忽略 image；省略它可以把上传字节降到 0。
  if (imageFile) {
    form.append("image", imageFile)
  }
  if (revision) {
    form.append("revision", revision)
  }
  // FileManager 打开的原图：首次编辑让服务端按 tab+filename 读盘，省掉
  // 一次原图上传；有 revision 后服务端已经在 canonical 像素上继续编辑。
  if (!imageFile && !revision && mediaRef) {
    form.append("media_tab", mediaRef.tab)
    form.append("media_name", mediaRef.filename)
  }
  // 交互编辑优先传笔迹，服务端按原图尺寸栅格化；只有插件/调整掩膜
  //（extraMasks 非空）才回退到整图 PNG。
  if (maskStrokes !== null) {
    form.append("mask_strokes", JSON.stringify(maskStrokes))
  }
  if (mask) {
    form.append("mask", mask)
  }
  if (paintByExampleImage) {
    form.append(
      "paint_by_example_example_image",
      await convertToBase64(paintByExampleImage)
    )
  }
  const fields: Record<string, string | number | boolean> = {
    ldm_steps: settings.ldmSteps,
    ldm_sampler: settings.ldmSampler,
    zits_wireframe: settings.zitsWireframe,
    cv2_flag: settings.cv2Flag,
    cv2_radius: settings.cv2Radius,
    hd_strategy: HD_STRATEGY,
    hd_strategy_crop_trigger_size: HD_STRATEGY_CROP_TRIGGER_SIZE,
    hd_strategy_crop_margin: HD_STRATEGY_CROP_MARGIN,
    hd_strategy_resize_limit: HD_STRATEGY_RESIZE_LIMIT,
    prompt: settings.prompt,
    negative_prompt: settings.negativePrompt,
    use_croper: settings.showCropper,
    croper_x: croperRect.x,
    croper_y: croperRect.y,
    croper_height: croperRect.height,
    croper_width: croperRect.width,
    use_extender: settings.showExtender,
    extender_x: extenderState.x,
    extender_y: extenderState.y,
    extender_height: extenderState.height,
    extender_width: extenderState.width,
    sd_strength: settings.sdStrength,
    sd_steps: settings.sdSteps,
    sd_guidance_scale: settings.sdGuidanceScale,
    sd_sampler: settings.sdSampler,
    sd_seed: settings.seedFixed ? settings.seed : -1,
    sd_match_histograms: settings.sdMatchHistograms,
    sd_lcm_lora: settings.enableLCMLora,
    p2p_image_guidance_scale: settings.p2pImageGuidanceScale,
    enable_controlnet: settings.enableControlnet,
    controlnet_conditioning_scale: settings.controlnetConditioningScale,
    controlnet_method: settings.controlnetMethod
      ? settings.controlnetMethod
      : "",
    enable_brushnet: settings.enableBrushNet,
    brushnet_method: settings.brushnetMethod ? settings.brushnetMethod : "",
    brushnet_conditioning_scale: settings.brushnetConditioningScale,
    enable_powerpaint_v2: settings.enablePowerPaintV2,
    powerpaint_task: settings.showExtender
      ? PowerPaintTask.outpainting
      : settings.powerpaintTask,
  }
  for (const [key, value] of Object.entries(fields)) {
    form.append(key, String(value))
  }

  const res = await api.post("/inpaint", form, { responseType: "blob" })
  return {
    blob: res.data as Blob,
    seed: res.headers["x-seed"] as string | undefined,
    revision: res.headers["x-revision"] as string | undefined,
    width: headerInt(res.headers["x-image-width"]),
    height: headerInt(res.headers["x-image-height"]),
    preview: res.headers["x-image-preview"] === "1",
    patch: headerPatch(res.headers["x-image-patch"]),
  }
}

export async function getServerConfig(): Promise<ServerConfig> {
  const res = await api.get(`/server-config`)
  return res.data
}

export async function switchModel(name: string): Promise<ModelInfo> {
  const res = await api.post(`/model`, { name })
  return res.data
}

export async function switchPluginModel(
  plugin_name: string,
  model_name: string
) {
  return api.post(`/switch_plugin_model`, { plugin_name, model_name })
}

export async function currentModel(): Promise<ModelInfo> {
  const res = await api.get("/model")
  return res.data
}

export async function runPlugin(
  genMask: boolean,
  name: string,
  imageFile: File,
  upscale?: number,
  clicks?: number[][]
) {
  const imageBase64 = await convertToBase64(imageFile)
  const p = genMask ? "run_plugin_gen_mask" : "run_plugin_gen_image"
  const res = await api.post(
    `/${p}`,
    {
      name,
      image: imageBase64,
      scale: upscale,
      clicks,
    },
    { responseType: "blob" }
  )
  return { blob: res.data as Blob }
}

async function getMedia(tab: string, filename: string): Promise<Blob> {
  const res = await api.get("/media_file", {
    params: { tab, filename },
    responseType: "blob",
  })
  return res.data
}

export async function getMediaFile(tab: string, filename: string) {
  const blob = await getMedia(tab, filename)
  return new File([blob], filename, {
    type: blob.type || "image/png",
  })
}

export async function getMediaBlob(tab: string, filename: string) {
  return getMedia(tab, filename)
}

// FE-3/D-19：signal 供调用方取消（tab 快速切换时丢弃过期响应）
export async function getMedias(
  tab: string,
  options: {
    limit?: number
    offset?: number
    sort?: string
    order?: string
  } = {},
  signal?: AbortSignal
): Promise<{ items: Filename[]; total: number }> {
  const res = await api.get(`medias`, { params: { tab, ...options }, signal })
  const total = Number(res.headers["x-total-count"])
  return {
    items: res.data,
    total: Number.isFinite(total) ? total : res.data.length,
  }
}

// 唯一导出出口。revision 失效（切图/逐出/重启）时回传图片字节重试。
export async function exportImage(
  revision: string | null,
  fallback: () => Promise<File>
): Promise<{ blob: Blob; mimeType: string }> {
  const request = (fields: Record<string, string>, image?: File) => {
    const form = new FormData()
    for (const [key, value] of Object.entries(fields)) {
      form.append(key, value)
    }
    if (image) {
      form.append("image", image)
    }
    return api.post("/export", form, { responseType: "blob" })
  }

  let res: AxiosResponse<Blob> | undefined
  if (revision) {
    try {
      res = await request({ revision })
    } catch (error) {
      if (httpStatus(error) !== 410) {
        throw error
      }
    }
  }
  if (!res) {
    res = await request({}, await fallback())
  }
  return {
    blob: res.data as Blob,
    mimeType:
      (res.headers["content-type"] as string | undefined) ??
      "application/octet-stream",
  }
}

export async function saveBlobToOutput(
  blob: Blob,
  filename: string,
  mimeType: string
) {
  // 服务端原样写盘（api_save_image 直接按 filename 落地），扩展名必须与
  // 实际字节一致，否则落盘文件名不副实（CONS-3）。
  const safeName = buildDownloadName(filename, "", mimeType)
  const file = new File([blob], safeName, { type: mimeType })
  const fd = new FormData()
  fd.append("file", file)
  try {
    await api.post("/save_image", fd)
  } catch (error) {
    throw new Error(i18n.t("api.saveImageError", { error: String(error) }))
  }
}

export async function getGenInfo(
  file: File | null,
  mediaRef: MediaRef | null = null
): Promise<GenInfo> {
  const fd = new FormData()
  if (file) {
    fd.append("file", file)
  }
  if (!file && mediaRef) {
    fd.append("media_tab", mediaRef.tab)
    fd.append("media_name", mediaRef.filename)
  }
  const res = await api.post(`/gen-info`, fd)
  return res.data
}

export async function postAdjustMask(
  mask: File | Blob,
  operate: "expand" | "shrink" | "reverse",
  kernel_size: number
) {
  const maskBase64 = await convertToBase64(mask)
  const res = await api.post(
    "/adjust_mask",
    {
      mask: maskBase64,
      operate: operate,
      kernel_size: kernel_size,
    },
    { responseType: "blob" }
  )
  return res.data
}
