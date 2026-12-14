"use client";
// Prism UI {"code":"PUI-5235","anchor":"planned-the-change1-2s","view":"","screen":"both","up":0,"mobileUp":0,"name":"RunStep"}
import { ArcSurface, type ArcSurfaceProps, type BindPart, type Layout } from "../shared/arc/studio/Surface";
import "../shared/arc/studio/agent-run.css";

const layout: Layout = {
  name: "fragment-pui-5235-25727c2d54",
  desktop: 13, mobile: 15, actions: {},
  nodes: [
    ["path","",{"d":"M11.017 2.814a1 1 0 0 1 1.966 0l1.051 5.558a2 2 0 0 0 1.594 1.594l5.558 1.051a1 1 0 0 1 0 1.966l-5.558 1.051a2 2 0 0 0-1.594 1.594l-1.051 5.558a1 1 0 0 1-1.966 0l-1.051-5.558a2 2 0 0 0-1.594-1.594l-5.558-1.051a1 1 0 0 1 0-1.966l5.558-1.051a2 2 0 0 0 1.594-1.594z"}],
    ["svg","ar235-t",{"width":"16","height":"16","viewBox":"0 0 24 24","fill":"none","stroke":"currentColor","strokeWidth":"1.75","strokeLinecap":"round","strokeLinejoin":"round","aria-hidden":"true"},0],
    ["span","ar235-u",null,1],
    ["span","ar235-m",null,"Planned the change"],
    ["span","ar235-v",null,3],
    ["span","ar235-w",null,4],
    ["span","ar235-x",null,"1.2s"],
    ["path","ar235-y",{"d":"M4.5 12.5l5 5L19.5 7","pathLength":"1","strokeDashoffset":"0"}],
    ["svg","ar235-i",{"width":"14","height":"14","viewBox":"0 0 24 24","fill":"none","stroke":"currentColor","strokeWidth":"2.25","strokeLinecap":"round","strokeLinejoin":"round","aria-hidden":"true"},7],
    ["span","ar235-z",{"aria-hidden":"true"},8],
    ["path","",{"d":"m6 9 6 6 6-6"}],
    ["svg","ar235-t",{"width":"16","height":"16","viewBox":"0 0 24 24","fill":"none","stroke":"currentColor","strokeWidth":"1.75","strokeLinecap":"round","strokeLinejoin":"round","aria-hidden":"true"},10],
    ["span","ar235-A",{"aria-hidden":"true"},11],
    ["button","ar235-B",{"type":"button","id":"@u32","aria-expanded":"false","data-event":"planned-the-change1-2s","data-prism-id":"PUI-5235","data-prism-fragment":"planned-the-change1-2s"},2,5,6,9,12],
    ["span","ar235-aI",null,"1.2s"],
    ["button","ar235-aJ",{"type":"button","id":"@u32","aria-expanded":"false","data-event":"planned-the-change1-2s","data-prism-id":"PUI-5235","data-prism-fragment":"planned-the-change1-2s"},2,5,14,9,12],
  ],
};

type Props = Pick<ArcSurfaceProps, "className" | "style" | "labels" | "slots" | "onAction" | "onFieldChange"> & { bind?: BindPart };
export function RunStep({ onAction, ...props }: Props) {
  return <ArcSurface {...props} layout={layout} onAction={event => { onAction?.(event); return false; }} />;
}
