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

const windowSize = 5;

export function Pagination({ page, pageCount, onPageChange, label = "Pagination" }: PaginationProps) {
  const count = Math.max(0, Math.floor(pageCount));
  if (!count) return <nav className={styles.nav} aria-label={label} />;

  const currentPage = Math.min(Math.max(1, Math.floor(page)), count);
  // Keep the same buttons throughout each group. Fit the last five at the end.
  const groupStart = Math.floor((currentPage - 1) / windowSize) * windowSize + 1;
  const start = Math.min(groupStart, Math.max(1, count - windowSize + 1));
  const visible = Array.from({ length: Math.min(count, windowSize) }, (_, index) => start + index);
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
      {visible.map((number) => (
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
      ))}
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
