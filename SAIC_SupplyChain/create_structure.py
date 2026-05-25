import os

# 项目根目录（脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 定义要创建的文件夹
folders = [
    "data",
    "notebooks",
    "src",
    "templates",
    "model",
]

# 定义要创建的空文件（路径相对于 BASE_DIR）
files = [
    "src/generate_data.py",
    "src/risk_model.py",
    "src/inventory_policy.py",
    "src/utils.py",
    "app.py",
    "README.md",
    "requirements.txt",
]

# 批量创建文件夹
for folder in folders:
    path = os.path.join(BASE_DIR, folder)
    os.makedirs(path, exist_ok=True)
    print(f"📁 已创建目录: {folder}")

# 批量创建空文件（如果不存在）
for file in files:
    path = os.path.join(BASE_DIR, file)
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            # 可选：给 .py 文件加个简单注释
            if file.endswith(".py"):
                f.write(f"# {os.path.basename(file)}\n")
            elif file.endswith(".md"):
                f.write("# 项目名称\n")
            elif file.endswith(".txt"):
                f.write("# 依赖列表\n")
        print(f"📄 已创建文件: {file}")
    else:
        print(f"⏭️  跳过已存在: {file}")

print("\n✅ 项目骨架生成完毕！")