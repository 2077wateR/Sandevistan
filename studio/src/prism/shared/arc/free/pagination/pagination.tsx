"use client";
import { ChevronLeft as NavArrowLeft, ChevronRight as NavArrowRight } from "lucide-react";
import { tr } from "../../../../../i18n.ts";
import styles from "./pagination.module.css";

export interface PaginationProps {
  page: number;
  pageCount: number;
  onPageChange: (page: number) => void;
  label?: string;
}

const maxNeighbors = 2;

export function Pagination({ page, pageCount, onPageChange, label = "Pagination" }: PaginationProps) {
  const count = Math.max(0, Math.floor(pageCount));
  if (!count) return <nav className={styles.nav} aria-label={label} />;

  const currentPage = Math.min(Math.max(1, Math.floor(page)), count);
  // Reserve equal space on each side of the current page, including at the ends.
  const neighbors = Math.min(maxNeighbors, count - 1);
  const slots = Array.from({ length: 2 * neighbors + 1 }, (_, index) => currentPage - neighbors + index);
  return (
    <nav className={styles.nav} aria-label={label}>
      <button
        type="button"
        className={styles.step}
        onClick={() => onPageChange(currentPage - 1)}
        disabled={currentPage <= 1}
        aria-label={tr("上一页")}
      >
        <NavArrowLeft width={16} height={16} aria-hidden="true" />
      </button>
      {slots.map((number) => {
        if (number < 1 || number > count) {
          return <span key={number} className={styles.emptySlot} aria-hidden="true" />;
        }
        return (
          <button
            type="button"
            key={number}
            data-page={number}
            onClick={() => onPageChange(number)}
            aria-label={tr("第 {0} 页", number)}
            aria-current={currentPage === number ? "page" : undefined}
          >
            {number}
          </button>
        );
      })}
      <button
        type="button"
        className={styles.step}
        onClick={() => onPageChange(currentPage + 1)}
        disabled={currentPage >= count}
        aria-label={tr("下一页")}
      >
        <NavArrowRight width={16} height={16} aria-hidden="true" />
      </button>
    </nav>
  );
}

export default Pagination;
