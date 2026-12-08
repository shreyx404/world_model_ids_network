import type { ReactNode } from "react";

// Scientific plate wrapper with corner crosshairs, caption, and right marginalia slot.
interface FigureProps {
  plateNumber?: string;
  caption: string;
  ariaSummary: string;
  marginalia?: ReactNode;
  children: ReactNode;
}

function Crosshair({ className }: { className: string }) {
  return (
    <span
      aria-hidden="true"
      className={`pointer-events-none absolute font-mono text-[10px] leading-none text-[#8E8A7E]/60 ${className}`}
    >
      +
    </span>
  );
}

export function Figure({
  plateNumber,
  caption,
  ariaSummary,
  marginalia,
  children,
}: FigureProps) {
  return (
    <figure className="figure-enter grid grid-cols-1 gap-8 lg:grid-cols-12">
      <div className={marginalia ? "lg:col-span-8" : "lg:col-span-12"}>
        <div className="relative border border-[#2B2E31] bg-[#131518]/60 p-4 sm:p-6">
          <Crosshair className="-left-1.5 -top-2" />
          <Crosshair className="-right-1.5 -top-2" />
          <Crosshair className="-bottom-2 -left-1.5" />
          <Crosshair className="-bottom-2 -right-1.5" />

          {plateNumber && (
            <div className="mono-label mb-3 text-[#D9B878]">{plateNumber}</div>
          )}

          <div role="region" aria-label={ariaSummary}>
            {children}
          </div>
          <p className="sr-only">{ariaSummary}</p>
        </div>

        <figcaption className="mt-3 border-l border-[#2B2E31] pl-3 text-sm text-[#8E8A7E]">
          {caption}
        </figcaption>
      </div>

      {marginalia && (
        <aside className="flex flex-col justify-start gap-4 border-t border-[#2B2E31] pt-4 lg:col-span-4 lg:border-l lg:border-t-0 lg:pl-6 lg:pt-0">
          {marginalia}
        </aside>
      )}
    </figure>
  );
}
