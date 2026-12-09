import { IconButton } from "@/components/ui/button"
import { useToggle } from "@uidotdev/usehooks"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from "./ui/dialog"
import { Settings } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useForm } from "react-hook-form"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import {
  Form,
  FormControl,
  FormDescription,
  FormField,
  FormItem,
  FormLabel,
} from "@/components/ui/form"
import { Switch } from "./ui/switch"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./ui/tabs"
import { useEffect, useState } from "react"
import { cn, getErrorMessage } from "@/lib/utils"
import { useQuery } from "@tanstack/react-query"
import { getServerConfig, switchModel, switchPluginModel } from "@/lib/api"
import { ModelInfo, PluginName } from "@/lib/types"
import { useStore } from "@/lib/states"
import { ScrollArea } from "./ui/scroll-area"
import { useToast } from "./ui/use-toast"
import Spinner from "@/components/ui/spinner"
import {
  AlertDialog,
  AlertDialogContent,
  AlertDialogHeader,
} from "./ui/alert-dialog"
import {
  HD_STRATEGY_FOLLOW_SERVER,
  HD_STRATEGY_OPTIONS,
  MODEL_TYPE_DIFFUSERS_SD,
  MODEL_TYPE_DIFFUSERS_SDXL,
  MODEL_TYPE_DIFFUSERS_SDXL_INPAINT,
  MODEL_TYPE_DIFFUSERS_SD_INPAINT,
  MODEL_TYPE_INPAINT,
  MODEL_TYPE_OTHER,
} from "@/lib/const"
import useHotKey from "@/hooks/useHotkey"
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "./ui/select"
import { Label } from "./ui/label"
import { SUPPORTED_LOCALES, localeDisplayName } from "@/lib/i18n"

// 设置面板只有受控开关和下拉框，值都来自本地 state 或 serverConfig，没有
// 用户自由输入的文本，因此不需要 zod 校验，直接用类型描述表单值。
type SettingsFormValues = {
  enableDownloadMask: boolean
  enableManualInpainting: boolean
  enableAutoExtractPrompt: boolean
  removeBGModel: string
  realesrganModel: string
  interactiveSegModel: string
}

const TAB_GENERAL = "general"
const TAB_MODEL = "model"
const TAB_PLUGINS = "plugins"

const TAB_NAMES = [TAB_MODEL, TAB_GENERAL, TAB_PLUGINS] as const

// tab 状态值保持稳定标识符，显示名走语言包（key 是字面量，t() 的类型检查仍生效）。
const TAB_LABEL_KEYS = {
  [TAB_GENERAL]: "settings.tabs.general",
  [TAB_MODEL]: "settings.tabs.model",
  [TAB_PLUGINS]: "settings.tabs.plugins",
} as const

// react-query 只有这里用（拉一次 serverConfig）。原来 Provider 挂在 main.tsx，
// 导致 @tanstack/query-core 无条件进首屏 chunk；Settings 是按需加载的，把
// Provider 一起收进来，这块就只在真正打开设置面板时才下载。
const queryClient = new QueryClient()

export function SettingsDialog() {
  return (
    <QueryClientProvider client={queryClient}>
      <SettingsDialogContent />
    </QueryClientProvider>
  )
}

function SettingsDialogContent() {
  const [open, toggleOpen] = useToggle(false)
  const [tab, setTab] = useState(TAB_MODEL)
  const [
    updateAppState,
    settings,
    updateSettings,
    setAppModel,
    setServerConfig,
  ] = useStore((state) => [
    state.updateAppState,
    state.settings,
    state.updateSettings,
    state.setModel,
    state.setServerConfig,
  ])
  const { toast } = useToast()
  const { t, i18n } = useTranslation()
  const [model, setModel] = useState<ModelInfo>(settings.model)
  const [modelSwitchingTexts, setModelSwitchingTexts] = useState<string[]>([])
  const openModelSwitching = modelSwitchingTexts.length > 0
  useEffect(() => {
    setModel(settings.model)
  }, [settings.model])

  const {
    data: serverConfig,
    status,
    refetch,
  } = useQuery({
    queryKey: ["serverConfig"],
    queryFn: getServerConfig,
  })

  // 1. Define your form.
  const form = useForm<SettingsFormValues>({
    defaultValues: {
      enableDownloadMask: settings.enableDownloadMask,
      enableManualInpainting: settings.enableManualInpainting,
      enableAutoExtractPrompt: settings.enableAutoExtractPrompt,
      removeBGModel: serverConfig?.removeBGModel,
      realesrganModel: serverConfig?.realesrganModel,
      interactiveSegModel: serverConfig?.interactiveSegModel,
    },
  })

  useEffect(() => {
    if (serverConfig) {
      setServerConfig(serverConfig)
      form.setValue("removeBGModel", serverConfig.removeBGModel)
      form.setValue("realesrganModel", serverConfig.realesrganModel)
      form.setValue("interactiveSegModel", serverConfig.interactiveSegModel)
    }
  }, [form, serverConfig, setServerConfig])

  async function onSubmit(values: SettingsFormValues) {
    updateSettings({
      enableDownloadMask: values.enableDownloadMask,
      enableManualInpainting: values.enableManualInpainting,
      enableAutoExtractPrompt: values.enableAutoExtractPrompt,
    })

    const shouldSwitchModel = model.name !== settings.model.name
    const shouldSwitchRemoveBGModel =
      serverConfig?.removeBGModel !== values.removeBGModel && removeBGEnabled
    const shouldSwitchRealesrganModel =
      serverConfig?.realesrganModel !== values.realesrganModel &&
      realesrganEnabled
    const shouldSwitchInteractiveModel =
      serverConfig?.interactiveSegModel !== values.interactiveSegModel &&
      interactiveSegEnabled

    const showModelSwitching =
      shouldSwitchModel ||
      shouldSwitchRemoveBGModel ||
      shouldSwitchRealesrganModel ||
      shouldSwitchInteractiveModel

    if (showModelSwitching) {
      const newModelSwitchingTexts: string[] = []
      if (shouldSwitchModel) {
        newModelSwitchingTexts.push(
          t("settings.switchingModel", {
            from: settings.model.name,
            to: model.name,
          })
        )
      }
      if (shouldSwitchRemoveBGModel) {
        newModelSwitchingTexts.push(
          t("settings.switchingRemoveBG", {
            from: serverConfig?.removeBGModel,
            to: values.removeBGModel,
          })
        )
      }
      if (shouldSwitchRealesrganModel) {
        newModelSwitchingTexts.push(
          t("settings.switchingRealESRGAN", {
            from: serverConfig?.realesrganModel,
            to: values.realesrganModel,
          })
        )
      }
      if (shouldSwitchInteractiveModel) {
        newModelSwitchingTexts.push(
          t("settings.switchingInteractive", {
            plugin: PluginName.InteractiveSeg,
            from: serverConfig?.interactiveSegModel,
            to: values.interactiveSegModel,
          })
        )
      }
      setModelSwitchingTexts(newModelSwitchingTexts)

      updateAppState({ disableShortCuts: true })

      if (shouldSwitchModel) {
        try {
          const newModel = await switchModel(model.name)
          toast({
            title: t("settings.switchToSuccess", { name: newModel.name }),
          })
          setModel(newModel)
          setAppModel(newModel)
        } catch (error) {
          toast({
            variant: "destructive",
            title: t("settings.switchToFailed", {
              name: model.name,
              error: getErrorMessage(error),
            }),
          })
          setModel(settings.model)
        }
      }

      if (shouldSwitchRemoveBGModel) {
        try {
          await switchPluginModel(PluginName.RemoveBG, values.removeBGModel)
        } catch (error) {
          toast({
            variant: "destructive",
            title: t("settings.switchRemoveBGFailed", {
              model: values.removeBGModel,
              error: getErrorMessage(error),
            }),
          })
        }
      }

      if (shouldSwitchRealesrganModel) {
        try {
          await switchPluginModel(PluginName.RealESRGAN, values.realesrganModel)
        } catch (error) {
          toast({
            variant: "destructive",
            title: t("settings.switchRealESRGANFailed", {
              model: values.realesrganModel,
              error: getErrorMessage(error),
            }),
          })
        }
      }

      if (shouldSwitchInteractiveModel) {
        try {
          await switchPluginModel(
            PluginName.InteractiveSeg,
            values.interactiveSegModel
          )
        } catch (error) {
          toast({
            variant: "destructive",
            title: t("settings.switchInteractiveFailed", {
              plugin: PluginName.InteractiveSeg,
              model: values.interactiveSegModel,
              error: getErrorMessage(error),
            }),
          })
        }
      }

      setModelSwitchingTexts([])
      updateAppState({ disableShortCuts: false })

      refetch()
    }
  }

  useHotKey(
    "s",
    () => {
      toggleOpen()
      if (open) {
        onSubmit(form.getValues())
      }
    },
    [open, form, model, serverConfig]
  )

  if (status !== "success") {
    return <></>
  }

  const modelInfos = serverConfig.modelInfos
  const plugins = serverConfig.plugins
  const removeBGEnabled = plugins.some(
    (plugin) => plugin.name === PluginName.RemoveBG
  )
  const realesrganEnabled = plugins.some(
    (plugin) => plugin.name === PluginName.RealESRGAN
  )
  const interactiveSegEnabled = plugins.some(
    (plugin) => plugin.name === PluginName.InteractiveSeg
  )

  function onOpenChange(value: boolean) {
    toggleOpen()
    if (!value) {
      onSubmit(form.getValues())
    }
  }

  function onModelSelect(info: ModelInfo) {
    setModel(info)
  }

  function renderModelList(model_types: string[]) {
    if (!modelInfos) {
      return <div>{t("settings.pleaseDownloadModelFirst")}</div>
    }
    return modelInfos
      .filter((info) => model_types.includes(info.model_type))
      .map((info: ModelInfo) => {
        return (
          <div
            key={info.name}
            onClick={() => onModelSelect(info)}
            className="px-2"
          >
            <div
              className={cn([
                info.name === model.name
                  ? "bg-primary/10 text-primary"
                  : "hover:bg-accent",
                "rounded-md px-2 py-2 transition-colors duration-mx2 ease-mx",
                "cursor-default",
              ])}
            >
              <div className="text-base">{info.name}</div>
            </div>
            <Separator className="my-1" />
          </div>
        )
      })
  }

  function renderModelSettings() {
    let defaultTab = MODEL_TYPE_INPAINT
    for (const info of modelInfos) {
      if (model.name === info.name) {
        defaultTab = info.model_type
        if (defaultTab === MODEL_TYPE_DIFFUSERS_SDXL) {
          defaultTab = MODEL_TYPE_DIFFUSERS_SD
        }
        if (defaultTab === MODEL_TYPE_DIFFUSERS_SDXL_INPAINT) {
          defaultTab = MODEL_TYPE_DIFFUSERS_SD_INPAINT
        }
        break
      }
    }

    return (
      <div className="flex flex-col gap-4 w-[510px]">
        <div className="flex flex-col gap-4 rounded-md">
          <div className="font-medium">{t("settings.currentModel")}</div>
          <div>{model.name}</div>
        </div>

        <Separator />

        <div className="space-y-4  rounded-md">
          <div className="flex gap-1 items-center justify-start">
            <div className="font-medium">{t("settings.availableModels")}</div>
            {/* <IconButton tooltip="How to download new model">
              <Info size={20} strokeWidth={2} className="opacity-50" />
            </IconButton> */}
          </div>
          <Tabs defaultValue={defaultTab}>
            <TabsList>
              <TabsTrigger value={MODEL_TYPE_INPAINT}>
                {t("settings.modelType.inpaint")}
              </TabsTrigger>
              <TabsTrigger value={MODEL_TYPE_DIFFUSERS_SD}>
                {t("settings.modelType.sd")}
              </TabsTrigger>
              <TabsTrigger value={MODEL_TYPE_DIFFUSERS_SD_INPAINT}>
                {t("settings.modelType.sdInpaint")}
              </TabsTrigger>
              <TabsTrigger value={MODEL_TYPE_OTHER}>
                {t("settings.modelType.otherDiffusion")}
              </TabsTrigger>
            </TabsList>
            <ScrollArea className="h-[240px] w-full mt-2 outline-none border border-divider rounded-[var(--mx-r-sm)]">
              <TabsContent value={MODEL_TYPE_INPAINT}>
                {renderModelList([MODEL_TYPE_INPAINT])}
              </TabsContent>
              <TabsContent value={MODEL_TYPE_DIFFUSERS_SD}>
                {renderModelList([
                  MODEL_TYPE_DIFFUSERS_SD,
                  MODEL_TYPE_DIFFUSERS_SDXL,
                ])}
              </TabsContent>
              <TabsContent value={MODEL_TYPE_DIFFUSERS_SD_INPAINT}>
                {renderModelList([
                  MODEL_TYPE_DIFFUSERS_SD_INPAINT,
                  MODEL_TYPE_DIFFUSERS_SDXL_INPAINT,
                ])}
              </TabsContent>
              <TabsContent value={MODEL_TYPE_OTHER}>
                {renderModelList([MODEL_TYPE_OTHER])}
              </TabsContent>
            </ScrollArea>
          </Tabs>
        </div>
      </div>
    )
  }

  function renderGeneralSettings() {
    return (
      <div className="space-y-4 w-[510px]">
        <div className="flex items-center justify-between">
          <div className="space-y-0.5">
            <Label>{t("language.label")}</Label>
            <p className="text-[0.8rem] text-muted-foreground">
              {t("language.description")}
            </p>
          </div>
          <Select
            value={i18n.resolvedLanguage ?? "en"}
            onValueChange={(value) => {
              void i18n.changeLanguage(value)
            }}
          >
            <SelectTrigger className="w-auto">
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              {SUPPORTED_LOCALES.map((locale) => (
                <SelectItem key={locale} value={locale}>
                  {localeDisplayName(locale)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <Separator />

        <FormField
          control={form.control}
          name="enableManualInpainting"
          render={({ field }) => (
            <FormItem className="flex items-center justify-between">
              <div className="space-y-0.5">
                <FormLabel>{t("settings.enableManualInpainting")}</FormLabel>
                <FormDescription>
                  {t("settings.enableManualInpaintingDesc")}
                </FormDescription>
              </div>
              <FormControl>
                <Switch
                  checked={field.value}
                  onCheckedChange={field.onChange}
                />
              </FormControl>
            </FormItem>
          )}
        />

        <Separator />

        <FormField
          control={form.control}
          name="enableDownloadMask"
          render={({ field }) => (
            <FormItem className="flex items-center justify-between">
              <div className="space-y-0.5">
                <FormLabel>{t("settings.enableDownloadMask")}</FormLabel>
                <FormDescription>
                  {t("settings.enableDownloadMaskDesc")}
                </FormDescription>
              </div>
              <FormControl>
                <Switch
                  checked={field.value}
                  onCheckedChange={field.onChange}
                />
              </FormControl>
            </FormItem>
          )}
        />

        <Separator />

        <FormField
          control={form.control}
          name="enableAutoExtractPrompt"
          render={({ field }) => (
            <FormItem className="flex items-center justify-between">
              <div className="space-y-0.5">
                <FormLabel>{t("settings.enableAutoExtractPrompt")}</FormLabel>
                <FormDescription>
                  {t("settings.enableAutoExtractPromptDesc")}
                </FormDescription>
              </div>
              <FormControl>
                <Switch
                  checked={field.value}
                  onCheckedChange={field.onChange}
                />
              </FormControl>
            </FormItem>
          )}
        />

        <Separator />

        <div className="flex items-center justify-between">
          <div className="space-y-0.5">
            <Label>{t("settings.hdStrategy")}</Label>
            <p className="text-[0.8rem] text-muted-foreground">
              {t("settings.hdStrategyDesc")}
            </p>
          </div>
          <Select
            value={settings.hdStrategy || HD_STRATEGY_FOLLOW_SERVER}
            onValueChange={(value) =>
              updateSettings({
                hdStrategy: value === HD_STRATEGY_FOLLOW_SERVER ? "" : value,
              })
            }
          >
            <SelectTrigger className="w-auto">
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              <SelectGroup>
                <SelectItem value={HD_STRATEGY_FOLLOW_SERVER}>
                  {t("settings.hdStrategyFollowServer", {
                    strategy: serverConfig?.hdStrategy ?? "Crop",
                  })}
                </SelectItem>
                {HD_STRATEGY_OPTIONS.map((strategy) => (
                  <SelectItem key={strategy} value={strategy}>
                    {strategy}
                  </SelectItem>
                ))}
              </SelectGroup>
            </SelectContent>
          </Select>
        </div>
      </div>
    )
  }

  function renderPluginsSettings() {
    return (
      <div className="space-y-4 w-[510px]">
        <FormField
          control={form.control}
          name="removeBGModel"
          render={({ field }) => (
            <FormItem className="flex items-center justify-between">
              <div className="space-y-0.5">
                <FormLabel>{t("settings.removeBackground")}</FormLabel>
                <FormDescription>
                  {t("settings.removeBackgroundDesc")}
                </FormDescription>
              </div>
              <Select
                onValueChange={field.onChange}
                defaultValue={field.value}
                disabled={!removeBGEnabled}
              >
                <FormControl>
                  <SelectTrigger className="w-auto">
                    <SelectValue placeholder={t("settings.selectRemoveBgModel")} />
                  </SelectTrigger>
                </FormControl>
                <SelectContent align="end">
                  <SelectGroup>
                    {serverConfig?.removeBGModels.map((model) => (
                      <SelectItem key={model} value={model}>
                        {model}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                </SelectContent>
              </Select>
            </FormItem>
          )}
        />

        <Separator />

        <FormField
          control={form.control}
          name="realesrganModel"
          render={({ field }) => (
            <FormItem className="flex items-center justify-between">
              <div className="space-y-0.5">
                <FormLabel>{t("settings.realesrgan")}</FormLabel>
                <FormDescription>{t("settings.realesrganDesc")}</FormDescription>
              </div>
              <Select
                onValueChange={field.onChange}
                defaultValue={field.value}
                disabled={!realesrganEnabled}
              >
                <FormControl>
                  <SelectTrigger className="w-auto">
                    <SelectValue placeholder={t("settings.selectRealESRGANModel")} />
                  </SelectTrigger>
                </FormControl>
                <SelectContent align="end">
                  <SelectGroup>
                    {serverConfig?.realesrganModels.map((model) => (
                      <SelectItem key={model} value={model}>
                        {model}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                </SelectContent>
              </Select>
            </FormItem>
          )}
        />

        <Separator />

        <FormField
          control={form.control}
          name="interactiveSegModel"
          render={({ field }) => (
            <FormItem className="flex items-center justify-between">
              <div className="space-y-0.5">
                <FormLabel>{t("settings.interactiveSegmentation")}</FormLabel>
                <FormDescription>
                  {t("settings.interactiveSegmentationDesc")}
                </FormDescription>
              </div>
              <Select
                onValueChange={field.onChange}
                defaultValue={field.value}
                disabled={!interactiveSegEnabled}
              >
                <FormControl>
                  <SelectTrigger className="w-auto">
                    <SelectValue
                      placeholder={t("settings.selectInteractiveSegModel")}
                    />
                  </SelectTrigger>
                </FormControl>
                <SelectContent align="end">
                  <SelectGroup>
                    {serverConfig?.interactiveSegModels.map((model) => (
                      <SelectItem key={model} value={model}>
                        {model}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                </SelectContent>
              </Select>
            </FormItem>
          )}
        />
      </div>
    )
  }

  return (
    <>
      <AlertDialog open={openModelSwitching}>
        <AlertDialogContent>
          <AlertDialogHeader>
            {/* <AlertDialogDescription> */}
            <div className="flex flex-col justify-center items-center gap-4">
              <div role="status">
                <Spinner className="w-8 h-8 text-muted" />
                <span className="sr-only">{t("settings.loading")}</span>
              </div>

              {modelSwitchingTexts ? (
                <div className="flex flex-col">
                  {modelSwitchingTexts.map((text, index) => (
                    <div key={index}>{text}</div>
                  ))}
                </div>
              ) : (
                <></>
              )}
            </div>
            {/* </AlertDialogDescription> */}
          </AlertDialogHeader>
        </AlertDialogContent>
      </AlertDialog>
      <Dialog open={open} onOpenChange={onOpenChange}>
        <DialogTrigger asChild>
          <IconButton tooltip={t("settings.tooltip")}>
            <Settings />
          </IconButton>
        </DialogTrigger>
        <DialogContent
          className="max-w-3xl h-[600px]"
          // onEscapeKeyDown={(event) => event.preventDefault()}
          onOpenAutoFocus={(event) => event.preventDefault()}
          // onPointerDownOutside={(event) => event.preventDefault()}
        >
          <DialogTitle>{t("settings.title")}</DialogTitle>
          <Separator />

          <div className="flex flex-row space-x-8 h-full">
            <div className="flex flex-col space-y-1">
              {TAB_NAMES.map((item) => (
                <Button
                  key={item}
                  variant="ghost"
                  onClick={() => setTab(item)}
                  className={cn(
                    "relative justify-start overflow-visible",
                    tab === item
                      ? "bg-primary/10 text-primary hover:bg-primary/10 hover:text-primary"
                      : "hover:bg-accent",
                    "before:absolute before:left-0 before:h-[18px] before:w-[3px] before:rounded-full before:bg-primary before:transition-opacity before:duration-mx2",
                    tab === item ? "before:opacity-100" : "before:opacity-0"
                  )}
                >
                  {t(TAB_LABEL_KEYS[item])}
                </Button>
              ))}
            </div>
            <Separator orientation="vertical" />
            <Form {...form}>
              <div className="flex w-full justify-center">
                {/* 提交只有 onOpenChange 一条入口（Esc / 点遮罩 / Ok 都走它）。
                    所以这里用 div 而不是 form：Ok 放在 form 里默认是 submit，
                    会绕过 onOpenChange 再提交一次。 */}
                <div>
                  {tab === TAB_MODEL ? renderModelSettings() : <></>}
                  {tab === TAB_GENERAL ? renderGeneralSettings() : <></>}
                  {tab === TAB_PLUGINS ? renderPluginsSettings() : <></>}

                  <div className="absolute right-10 bottom-6">
                    <Button type="button" onClick={() => onOpenChange(false)}>
                      {t("settings.ok")}
                    </Button>
                  </div>
                </div>
              </div>
            </Form>
          </div>
        </DialogContent>
      </Dialog>
    </>
  )
}

export default SettingsDialog
