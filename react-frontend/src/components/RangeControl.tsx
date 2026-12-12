import type { CSSProperties } from "react";

type RangeControlProps = {
  label: string;
  description: string;
  value: number;
  onChange: (value: number) => void;
};

export function RangeControl({
  label,
  description,
  value,
  onChange,
}: RangeControlProps) {
  return (
    <label className="range-control">
      <span className="range-title">
        <span>
          <strong>{label}</strong>
          <small>{description}</small>
        </span>
        <b>{value}%</b>
      </span>
      <input
        aria-label={label}
        max={100}
        min={5}
        onChange={(event) => onChange(Number(event.target.value))}
        style={{ "--value": `${value}%` } as CSSProperties}
        type="range"
        value={value}
      />
    </label>
  );
}
