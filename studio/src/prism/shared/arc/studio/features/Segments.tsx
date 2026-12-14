import {isValidElement,type ReactNode} from 'react';
import SegmentedControl,{type Segment} from '../../free/segmented-control/segmented-control';
import {inside,type ElementProps} from './parts';

/** A plain, single-select group in an Arc layout is the same control as the
 * public SegmentedControl. Preserve the block's measured classes and event keys.
 * Slots with custom content or extra controls keep their original structure. */
export function segments(nodes:ReactNode[],group:Record<string,unknown>,onSelect:(key:string)=>void){
 if(nodes.length!==1||!isValidElement<ElementProps>(nodes[0])||nodes[0].type!=='div')return;
 const track=nodes[0];
 const buttons=inside(track);
 if(buttons.length<2||buttons.length>20)return;
 const choices:Segment[]=[];
 let selected='',indicator='';
 for(const button of buttons){
   const props=button.props;
   const event=props['data-event'];
   if(button.type!=='button'||!event||typeof event!=='string'||props.disabled||props['aria-disabled']!==undefined)return;
   if(Object.keys(props).some(k=>!['id','className','children','type','tabIndex','aria-pressed','data-event'].includes(k)))return;
   const active=props['aria-pressed']==='true';
   if(!active&&props['aria-pressed']!=='false')return;
   const parts=inside(button);
   const label=parts.at(-1);
   if(!label||label.type!=='span'||typeof label.props.children!=='string'||parts.length!==(active?2:1))return;
   if(active){
     if(selected||parts[0].props['aria-hidden']!=='true')return;
     indicator=String(parts[0].props.className);
     selected=event;
   }
   choices.push({value:event,label:label.props.children,action:event,classes:{button:String(props.className),label:String(label.props.className)}});
 }
 if(!selected||!indicator||new Set(choices.map(o=>o.value)).size!==choices.length)return;
 return <SegmentedControl key={String(group.key)} options={choices} value={selected} onValueChange={onSelect}
     label={String(group['aria-label']??'')} className={String(group.className)+' arc-native-segments'}
     classes={{track:String(track.props.className),selection:indicator}}/>;
}
