"use client";
// Prism UI {"code":"PUI-5217","anchor":"thought-for-4s","view":"","screen":"both","up":0,"mobileUp":0,"name":"ThoughtToggle"}
import { ArcSurface, type ArcSurfaceProps, type BindPart, type Layout } from "../shared/arc/studio/Surface";
import "../shared/arc/studio/ai-chat.css";

const layout: Layout = {
  name: "fragment-pui-5217-47f14596c8",
  desktop: 4, mobile: 4, actions: {},
  nodes: [
    ["span","ar217-b",null,"Thought for 4s"],
    ["span","ar217-i",null,0],
    ["path","",{"d":"m9 18 6-6-6-6"}],
    ["svg","ar217-d",{"width":"14","height":"14","viewBox":"0 0 24 24","fill":"none","stroke":"currentColor","strokeWidth":"1.75","strokeLinecap":"round","strokeLinejoin":"round","aria-hidden":"true"},2],
    ["button","ar217-A",{"type":"button","aria-expanded":"false","data-event":"thought-for-4s","data-prism-id":"PUI-5217","data-prism-fragment":"thought-for-4s"},1,3],
  ],
};

type Props = Pick<ArcSurfaceProps, "className" | "style" | "labels" | "slots" | "onAction" | "onFieldChange"> & { bind?: BindPart };
export function ThoughtToggle({ onAction, ...props }: Props) {
  return <ArcSurface {...props} layout={layout} onAction={event => { onAction?.(event); return false; }} />;
}
