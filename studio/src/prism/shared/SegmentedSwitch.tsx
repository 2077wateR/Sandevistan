'use client';

import { useId, type CSSProperties, type ReactNode } from 'react';
import './theme.css';

type Segment<Value extends string> = { value: Value; label: ReactNode; name?: string; lang?: string };

export function SegmentedSwitch<Value extends string>({ options, value, onChange, label, lang, className }: {
  options: readonly Segment<Value>[];
  value: Value;
  onChange: (value: Value) => void;
  label: string;
  lang?: string;
  className: string;
}) {
  const name = useId();
  const selectedIndex = options.findIndex((option) => option.value === value);

  return (
    <fieldset className={`prism-segmented-switch ${className}`} lang={lang}
      style={{ '--segment-count': options.length, '--segment-index': selectedIndex } as CSSProperties}>
      <legend>{label}</legend>
      {options.map((option) => (
        <label key={option.value} lang={option.lang}>
          <input type="radio" name={name} value={option.value} aria-label={option.name}
            checked={option.value === value} onChange={() => onChange(option.value)} />
          <span>{option.label}</span>
        </label>
      ))}
    </fieldset>
  );
}
