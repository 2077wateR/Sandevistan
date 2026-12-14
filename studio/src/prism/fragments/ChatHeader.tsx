"use client";
// Prism UI {"code":"PUI-5217","anchor":"new-chat","view":"","screen":"both","up":1,"mobileUp":1,"name":"ChatHeader"}
import { ArcSurface, type ArcSurfaceProps, type BindPart, type Layout } from "../shared/arc/studio/Surface";
import "../shared/arc/studio/ai-chat.css";

const layout: Layout = {
  name: "fragment-pui-5217-388b313b78",
  desktop: 17, mobile: 18, actions: {},
  nodes: [
    ["span","ar217-a",null,"Add region to orders"],
    ["span","ar217-b",null,0],
    ["span","ar217-c",null,1],
    ["path","",{"d":"m6 9 6 6 6-6"}],
    ["svg","ar217-d",{"width":"14","height":"14","viewBox":"0 0 24 24","fill":"none","stroke":"currentColor","strokeWidth":"1.75","strokeLinecap":"round","strokeLinejoin":"round","aria-hidden":"true"},3],
    ["button","ar217-e",{"type":"button","id":"@u4","aria-haspopup":"menu","aria-expanded":"false","aria-label":"Chats, current: Add region to orders","data-event":"chats-current-add-region-to-orders"},2,4],
    ["span","ar217-f",null],
    ["path","",{"d":"m4.7144 15.9555 4.7174-2.6471.079-.2307-.079-.1275h-.2307l-.7893-.0486-2.6956-.0729-2.3375-.0971-2.2646-.1214-.5707-.1215-.5343-.7042.0546-.3522.4797-.3218.686.0608 1.5179.1032 2.2767.1578 1.6514.0972 2.4468.255h.3886l.0546-.1579-.1336-.0971-.1032-.0972L6.973 9.8356l-2.55-1.6879-1.3356-.9714-.7225-.4918-.3643-.4614-.1578-1.0078.6557-.7225.8803.0607.2246.0607.8925.686 1.9064 1.4754 2.4893 1.8336.3643.3035.1457-.1032.0182-.0728-.164-.2733-1.3539-2.4467-1.445-2.4893-.6435-1.032-.17-.6194c-.0607-.255-.1032-.4674-.1032-.7285L6.287.1335 6.6997 0l.9957.1336.419.3642.6192 1.4147 1.0018 2.2282 1.5543 3.0296.4553.8985.2429.8318.091.255h.1579v-.1457l.1275-1.706.2368-2.0947.2307-2.6957.0789-.7589.3764-.9107.7468-.4918.5828.2793.4797.686-.0668.4433-.2853 1.8517-.5586 2.9021-.3643 1.9429h.2125l.2429-.2429.9835-1.3053 1.6514-2.0643.7286-.8196.85-.9046.5464-.4311h1.0321l.759 1.1293-.34 1.1657-1.0625 1.3478-.8804 1.1414-1.2628 1.7-.7893 1.36.0729.1093.1882-.0183 2.8535-.607 1.5421-.2794 1.8396-.3157.8318.3886.091.3946-.3278.8075-1.967.4857-2.3072.4614-3.4364.8136-.0425.0304.0486.0607 1.5482.1457.6618.0364h1.621l3.0175.2247.7892.522.4736.6376-.079.4857-1.2142.6193-1.6393-.3886-3.825-.9107-1.3113-.3279h-.1822v.1093l1.0929 1.0686 2.0035 1.8092 2.5075 2.3314.1275.5768-.3218.4554-.34-.0486-2.2039-1.6575-.85-.7468-1.9246-1.621h-.1275v.17l.4432.6496 2.3436 3.5214.1214 1.0807-.17.3521-.6071.2125-.6679-.1214-1.3721-1.9246L14.38 17.959l-1.1414-1.9428-.1397.079-.674 7.2552-.3156.3703-.7286.2793-.6071-.4614-.3218-.7468.3218-1.4753.3886-1.9246.3157-1.53.2853-1.9004.17-.6314-.0121-.0425-.1397.0182-1.4328 1.9672-2.1796 2.9446-1.7243 1.8456-.4128.164-.7164-.3704.0667-.6618.4008-.5889 2.386-3.0357 1.4389-1.882.929-1.0868-.0062-.1579h-.0546l-6.3385 4.1164-1.1293.1457-.4857-.4554.0608-.7467.2307-.2429 1.9064-1.3114Z"}],
    ["svg","ar217-g",{"viewBox":"0 0 24 24","fill":"currentColor","role":"img","aria-label":"","aria-hidden":"true"},7],
    ["span","ar217-h",null,"Claude Opus 5.5"],
    ["span","ar217-b",null,8,9],
    ["span","ar217-i",null,10],
    ["button","ar217-j",{"type":"button","id":"@u11","aria-haspopup":"menu","aria-expanded":"false","aria-label":"Model: Claude Opus 5.5","data-event":"model-claude-opus-5-5"},11,4],
    ["path","",{"d":"M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"}],
    ["path","",{"d":"M18.375 2.625a1 1 0 0 1 3 3l-9.013 9.014a2 2 0 0 1-.853.505l-2.873.84a.5.5 0 0 1-.62-.62l.84-2.873a2 2 0 0 1 .506-.852z"}],
    ["svg","ar217-k",{"width":"18","height":"18","viewBox":"0 0 24 24","fill":"none","stroke":"currentColor","strokeWidth":"1.75","strokeLinecap":"round","strokeLinejoin":"round","aria-hidden":"true"},13,14],
    ["button","ar217-l",{"type":"button","aria-label":"New chat","data-event":"new-chat"},15],
    ["header","ar217-m",{"data-prism-id":"PUI-5217","data-prism-fragment":"new-chat"},5,6,12,16],
    ["header","ar217-bA",{"data-prism-id":"PUI-5217","data-prism-fragment":"new-chat"},5,6,12,16],
  ],
};

type Props = Pick<ArcSurfaceProps, "className" | "style" | "labels" | "slots" | "onAction" | "onFieldChange"> & { bind?: BindPart };
export function ChatHeader({ onAction, ...props }: Props) {
  return <ArcSurface {...props} layout={layout} onAction={event => { onAction?.(event); return false; }} />;
}
