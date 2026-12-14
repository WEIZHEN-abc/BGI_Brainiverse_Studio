import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from neuroconv.datainterfaces import PhySortingInterface


def ensure_group_column_filled(sorting_path: str | os.PathLike) -> None:
    """
    确保 Phy sorting 目录下的 cluster_info.tsv 中存在有效的 group 列。

    spikeinterface 在内部用 pandas.query("group != '...'") 过滤
    exclude_cluster_groups；如果 cluster_info.tsv 缺失、没有 group 列，
    或其他 tsv/csv 文件合并后没有 group 列，就会抛出
    UndefinedVariableError: name 'group' is not defined。

    本函数按以下优先级回填 group 列：
      1. cluster_info.tsv 中已有的 group 值（非空）
      2. cluster_group.tsv 中的 group 列（用户在 phy 中的手动标注）
      3. cluster_info.tsv 中的 KSLabel 列（Kilosort 自动标签）
      4. 兜底：全部填为 'unsorted'
    如果 cluster_info.tsv 不存在，会根据 spike_clusters.npy 中的 cluster_id 新建。
    """
    sorting_path = Path(sorting_path)
    cluster_info_path = sorting_path / "cluster_info.tsv"

    if cluster_info_path.exists():
        try:
            cluster_info = pd.read_csv(cluster_info_path, delimiter="\t")
        except Exception as e:
            print(f"[WARN] 读取 cluster_info.tsv 失败，跳过 group 回填: {e}")
            return
    else:
        # cluster_info.tsv 不存在时，根据 spike_clusters.npy 新建一个最小版本
        spike_clusters_file = sorting_path / "spike_clusters.npy"
        if not spike_clusters_file.exists():
            print("[WARN] 找不到 cluster_info.tsv 和 spike_clusters.npy，无法回填 group 列")
            return
        try:
            spike_clusters = np.load(spike_clusters_file)
            cluster_ids = np.unique(spike_clusters).astype(int)
            cluster_info = pd.DataFrame({"cluster_id": cluster_ids})
            print(f"[INFO] cluster_info.tsv 不存在，已根据 spike_clusters.npy 生成基础信息（{len(cluster_ids)} 个 cluster）")
        except Exception as e:
            print(f"[WARN] 读取 spike_clusters.npy 失败，无法回填 group 列: {e}")
            return

    # 如果 group 列不存在，先创建空列
    if "group" not in cluster_info.columns:
        cluster_info["group"] = np.nan

    # 只要 group 列已经存在有效值，就不再覆盖
    if cluster_info["group"].notna().any():
        return

    group_source = None

    # 优先读取 cluster_group.tsv 中的 group 列（用户手动矫正结果）
    cluster_group_path = sorting_path / "cluster_group.tsv"
    if cluster_group_path.exists():
        try:
            cluster_group = pd.read_csv(cluster_group_path, delimiter="\t")
            if "cluster_id" in cluster_group.columns and "group" in cluster_group.columns:
                cluster_info = cluster_info.drop(columns=["group"], errors="ignore")
                cluster_info = pd.merge(
                    cluster_info, cluster_group[["cluster_id", "group"]],
                    on="cluster_id", how="left"
                )
                if cluster_info["group"].notna().any():
                    group_source = "cluster_group.tsv"
        except Exception as e:
            print(f"[WARN] 读取 cluster_group.tsv 失败: {e}")

    # 回退到 KSLabel
    if (group_source is None or cluster_info["group"].isna().all()) and "KSLabel" in cluster_info.columns:
        cluster_info["group"] = cluster_info["KSLabel"]
        group_source = "KSLabel"

    # 兜底：全部填为 unsorted
    if cluster_info["group"].isna().all():
        cluster_info["group"] = "unsorted"
        group_source = "unsorted (fallback)"

    try:
        cluster_info.to_csv(cluster_info_path, sep="\t", index=False)
        print(f"[INFO] 已用 {group_source} 回填 cluster_info.tsv 的 group 列")
    except Exception as e:
        print(f"[WARN] 写回 cluster_info.tsv 失败: {e}")


class phy_data:
    def __init__(self, project_path, sorting_path, check_out_path, selected_labels):
        self.project_path = project_path
        self.sorting_path = sorting_path
        self.check_out_path = check_out_path
        self.selected_labels = selected_labels or []
        self.Project_name = os.path.basename(self.project_path)

    def _ensure_group_column_filled(self):
        """兼容旧接口，调用模块级函数。"""
        ensure_group_column_filled(self.sorting_path)

    def export_to_nwb(self):
        """
        将尖峰分类结果导出为 NWB 文件
        """
        nwb_out_path = os.path.join(self.check_out_path, f"{self.Project_name}.nwb")

        if os.path.exists(nwb_out_path):
            print(f"[INFO] 已存在旧的 NWB 文件，正在删除: {nwb_out_path}")
            os.remove(nwb_out_path)

        print("[INFO] 正在初始化 PhySortingInterface...")

        all_tags = ["good", "mua", "noise", "unsorted"]
        want_keep = self.selected_labels if self.selected_labels else all_tags
        exclude = [tag for tag in all_tags if tag not in want_keep]

        # 在读取前确保 group 列有效，否则过滤会失效
        self._ensure_group_column_filled()

        interface = PhySortingInterface(
            folder_path=str(self.sorting_path),
            exclude_cluster_groups=exclude,
            verbose=False,
        )

        unit_ids = interface.sorting_extractor.get_unit_ids()
        if len(unit_ids) == 0:
            print("[ERROR] 过滤后没有剩余任何 cluster，无法导出 NWB。")
            print(f"        当前保留的标签: {want_keep}")
            print(f"        当前排除的标签: {exclude}")
            print("        可能原因：")
            print("          - phy 中没有 cluster 被标记为所选标签")
            print("          - cluster_info.tsv 中的 group 列与所选标签不匹配")
            raise SystemExit(1)

        metadata = interface.get_metadata()
        metadata["NWBFile"].update(
            session_start_time=datetime.now(ZoneInfo("Asia/Shanghai"))
        )

        print("[INFO] 正在执行 NWB 转换，请稍候...")

        interface.run_conversion(
            nwbfile_path=str(nwb_out_path),
            metadata=metadata,
        )

        print(f"[SUCCESS] 转换完成！NWB 文件已保存到:\n{nwb_out_path}")


def _parse_labels(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [label.strip() for label in raw.split(",") if label.strip()]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export Phy curation results to NWB")
    parser.add_argument("--project", required=True, help="Project root path")
    parser.add_argument("--sorting", required=True, help="Path to sorting results (phy folder)")
    parser.add_argument("--check", required=True, help="Destination folder for NWB output")
    parser.add_argument(
        "--labels",
        default="",
        help="Comma separated labels to keep (e.g. good,mua). Leave empty to keep all.",
    )
    args = parser.parse_args()

    exporter = phy_data(
        project_path=args.project,
        sorting_path=args.sorting,
        check_out_path=args.check,
        selected_labels=_parse_labels(args.labels),
    )
    exporter.export_to_nwb()
