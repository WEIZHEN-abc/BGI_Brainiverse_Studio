import os
import shutil


def create_dir(start, name):
    """在 start 目录下创建名为 name 的子文件夹。

    Returns:
        str | None: 成功时返回新文件夹路径；start 不存在或目标已存在时返回 None。
    """
    from workline.tab3_data_kilosort.run_sorting_cli import show_warning

    if not os.path.exists(start):
        show_warning(None, "路径错误", f"{start}不存在，创建失败")
        return None
    
    new_folder_path = os.path.join(start, name)
    
    # 检查新文件夹是否已存在
    if os.path.exists(new_folder_path):
        show_warning(None, "文件夹已存在", f"{new_folder_path}已经存在，创建失败")
        return None
    
    # 创建新文件夹
    else:
        os.makedirs(new_folder_path)
        print(f"新文件夹 {new_folder_path} 已创建。")
    
    return new_folder_path

def copy_dir(initial_folder,target_path):
    # 复制初始文件夹的内容到新文件夹，并重命名
    
    # 获取源文件夹名称
    folder_name = os.path.basename(initial_folder)
    # 构建目标路径
    dest_path = os.path.join(target_path, folder_name)
    
    dest_existed = os.path.exists(dest_path)
    try:
        # 复制文件夹
        shutil.copytree(initial_folder, dest_path)
        print(f"成功将 '{initial_folder}' 复制到 '{dest_path}'")
        
        return True, folder_name
        
    except Exception as e:
        from workline.tab3_data_kilosort.run_sorting_cli import show_warning

        # 仅清理本次复制新产生的半成品目录；dest_path 原本就存在时不动用户数据
        if not dest_existed and os.path.isdir(dest_path):
            shutil.rmtree(dest_path, ignore_errors=True)
        show_warning(None, "复制失败", f"复制过程中发生错误: {e}")
        print(f"复制失败: {e}")
        
        return False, folder_name


def copy_file(src_file, target_dir):
    """复制单个文件到目标目录
    
    Args:
        src_file: 源文件路径
        target_dir: 目标目录路径
    
    Returns:
        (success: bool, dest_file_path: str)
    """
    # 验证源文件存在
    if not os.path.isfile(src_file):
        print(f"[WARN] 源文件不存在或不是文件: {src_file}")
        return False, None
    
    # 验证目标目录存在
    if not os.path.isdir(target_dir):
        print(f"[WARN] 目标目录不存在: {target_dir}")
        try:
            os.makedirs(target_dir, exist_ok=True)
            print(f"[INFO] 已创建目标目录: {target_dir}")
        except Exception as e:
            print(f"[ERROR] 无法创建目标目录: {e}")
            return False, None
    
    # 获取文件名
    filename = os.path.basename(src_file)
    dest_file = os.path.join(target_dir, filename)
    
    try:
        # 复制文件
        shutil.copy2(src_file, dest_file)
        print(f"[INFO] 成功复制文件: '{src_file}' -> '{dest_file}'")
        return True, dest_file
        
    except Exception as e:
        print(f"[ERROR] 复制文件失败: {e}")
        return False, None

    
    
    
if __name__ == "__main__":
    import tempfile
    # 使用跨平台临时目录进行测试
    initial_folder = os.path.join(tempfile.gettempdir(), "test_initial_folder")
    target_folder = os.path.join(tempfile.gettempdir(), "test_target_folder")

    # 创建测试文件夹
    if not os.path.exists(initial_folder):
        os.makedirs(initial_folder)
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)

    copy_dir(initial_folder, target_folder)
