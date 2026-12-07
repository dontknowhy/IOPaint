import * as React from "react"
import io, { Socket } from "socket.io-client"
import { Progress } from "./ui/progress"
import { useStore } from "@/lib/states"

// eslint-disable-next-line react-refresh/only-export-components
export const API_ENDPOINT = import.meta.env.DEV
  ? import.meta.env.VITE_BACKEND
  : ""

const DiffusionProgress = () => {
  // 只订阅用到的字段：settings 每变一次（哪怕只是提示词多打一个字母）
  // 都会生成新对象，订阅整个对象会让这个常驻组件陪着重绘
  const [sdSteps, isInpainting, isSD] = useStore((state) => [
    state.settings.sdSteps,
    state.isInpainting,
    state.isSD(),
  ])

  const [isConnected, setIsConnected] = React.useState(false)
  const [step, setStep] = React.useState(0)
  const socketRef = React.useRef<Socket | null>(null)

  const progress = Math.min(Math.round((step / sdSteps) * 100), 100)

  React.useEffect(() => {
    const socket = io(API_ENDPOINT, { path: "/ws/socket.io" })
    socketRef.current = socket

    socket.on("connect", () => {
      setIsConnected(true)
    })

    socket.on("disconnect", () => {
      setIsConnected(false)
    })

    socket.on("diffusion_progress", (data) => {
      if (data) {
        setStep(data.step + 1)
      }
    })

    socket.on("diffusion_finish", () => {
      setStep(0)
    })

    return () => {
      socket.off("connect")
      socket.off("disconnect")
      socket.off("diffusion_progress")
      socket.off("diffusion_finish")
      socket.disconnect()
      socketRef.current = null
    }
  }, [])

  return (
    <div
      className="z-10 fixed bg-card w-[220px] left-1/2 -translate-x-1/2 top-[68px] h-[32px] flex justify-center items-center gap-[18px] border border-solid border-divider rounded-[var(--mx-r-sm)] pl-[8px] pr-[8px] shadow-mx-1"
      style={{
        visibility: isConnected && isInpainting && isSD ? "visible" : "hidden",
      }}
    >
      <Progress value={progress} />
      <div className="w-[45px] flex justify-center font-nums">{progress}%</div>
    </div>
  )
}

export default DiffusionProgress
