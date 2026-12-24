import { useEffect, useState } from 'react';
import { Expand, ImageOff, X } from 'lucide-react';

interface ShowcaseImageProps {
  src: string;
  alt: string;
  caption?: string;
  className?: string;
  imgClassName?: string;
  onZoom?: (asset: { src: string; alt: string; caption?: string }) => void;
}

/**
 * Resilient editorial figure with referrerPolicy, graceful fallback, and optional lightbox zoom.
 */
export function ShowcaseImage({
  src,
  alt,
  caption,
  className = '',
  imgClassName = 'h-full w-full object-contain',
  onZoom,
}: ShowcaseImageProps) {
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [src]);

  if (failed) {
    return (
      <div
        className={`flex flex-col items-center justify-center gap-2 border border-[#DDD6C8] bg-[#EFEAE0] p-4 text-center text-xs text-[#5F6875] ${className}`}
      >
        <ImageOff className="h-5 w-5 text-[#9A9184]" />
        <span className="font-medium text-[#1B2430]">{alt}</span>
        <span className="font-mono-tabular text-[11px] text-[#7A828E]">图像资源暂不可用</span>
      </div>
    );
  }

  return (
    <figure className={`group relative flex flex-col overflow-hidden border border-[#DDD6C8] bg-white ${className}`}>
      <div className="relative flex-1 min-h-0 overflow-hidden bg-[#FAF8F4]">
        <img
          src={src}
          alt={alt}
          loading="lazy"
          referrerPolicy="no-referrer"
          onError={() => setFailed(true)}
          className={`transition-transform duration-300 ${onZoom ? 'cursor-zoom-in group-hover:scale-[1.015]' : ''} ${imgClassName}`}
          onClick={onZoom ? () => onZoom({ src, alt, caption }) : undefined}
        />
        {onZoom && (
          <button
            type="button"
            onClick={() => onZoom({ src, alt, caption })}
            aria-label={`放大查看 ${alt}`}
            className="absolute right-2 top-2 grid h-7 w-7 place-items-center border border-[#DDD6C8] bg-white/92 text-[#1B2430] opacity-0 shadow-sm transition-opacity duration-200 hover:border-[#1D6B5C] hover:text-[#1D6B5C] group-hover:opacity-100 focus:opacity-100"
          >
            <Expand className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
      {caption && (
        <figcaption className="border-t border-[#EAE4D8] bg-[#FAF8F4] px-2.5 py-1.5 text-[11.5px] leading-snug text-[#4E5764]">
          {caption}
        </figcaption>
      )}
    </figure>
  );
}

export interface LightboxAsset {
  src: string;
  alt: string;
  caption?: string;
}

interface FigureLightboxProps {
  asset: LightboxAsset | null;
  onClose: () => void;
}

export function FigureLightbox({ asset, onClose }: FigureLightboxProps) {
  useEffect(() => {
    if (!asset) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [asset, onClose]);

  if (!asset) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={asset.alt}
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#1B2430]/82 p-4 backdrop-blur-sm sm:p-8"
      onClick={onClose}
    >
      <div
        className="relative flex max-h-[90vh] max-w-6xl flex-col overflow-hidden border border-[#DDD6C8] bg-[#F6F3EC] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-4 border-b border-[#DDD6C8] bg-white px-5 py-3">
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold text-[#1B2430]">{asset.alt}</div>
            {asset.caption && asset.caption !== asset.alt && (
              <div className="truncate text-xs text-[#5F6875]">{asset.caption}</div>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭大图"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center border border-[#DDD6C8] bg-[#F6F3EC] text-[#1B2430] transition-colors hover:border-[#1D6B5C] hover:text-[#1D6B5C]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto bg-[#FAF8F4] p-4">
          <img
            src={asset.src}
            alt={asset.alt}
            referrerPolicy="no-referrer"
            className="max-h-[76vh] max-w-full object-contain"
          />
        </div>
      </div>
    </div>
  );
}
