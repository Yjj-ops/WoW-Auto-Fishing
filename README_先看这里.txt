WoW Auto Fishing - Windows EXE 云端构建包

你不需要在自己的电脑安装 Python。这个包通过 GitHub Actions 的 Windows 云端运行器编译 EXE。

一、上传到 GitHub
1. 登录 https://github.com
2. 点击右上角 + -> New repository。
3. 仓库名称填写 WoW-Auto-Fishing，建议选择 Public（公开仓库便于使用免费 Actions），创建仓库。
4. 在仓库页面选择 Add file -> Upload files。
5. 解压本 ZIP，把里面的所有文件和文件夹（包括 .github 文件夹）拖进去。
6. 点击 Commit changes。

二、下载 EXE
1. 打开仓库上方 Actions 标签。
2. 点击左侧 Build Windows EXE。
3. 如果没有自动运行，点 Run workflow -> Run workflow。
4. 等待任务变成绿色成功。
5. 打开这次运行记录页面，拉到 Artifacts 区域。
6. 下载 WoW-Auto-Fishing-Windows.zip，解压得到 WoW_Auto_Fishing.exe。

三、使用
1. 将 EXE 放在一个单独文件夹中并运行。
2. 首次启动会把内置声音模板复制到 EXE 同目录。
3. 程序监听 Windows 默认播放设备的系统回环声音。
4. 可在程序内重新录制模板；模板保存在 EXE 同目录。
5. 游戏窗口需要能接收空格键。

说明
- 本构建包包含从你提供的录像约 23 秒附近提取的初始声音模板。
- 声音识别阈值、冷却时间和第二次空格延迟都可在程序界面调整。
- 目前是实验性原型，未在你的电脑和游戏环境中实测。
- EXE 可能被 Windows SmartScreen 或杀毒软件提示未知发布者，这是因为它不是经过代码签名的商业软件；请只从你自己的 GitHub 构建记录下载。
- 自动化操作可能违反游戏规则或触发反作弊措施，请先确认暴雪当前政策。
- 公开仓库会公开源代码和声音模板；不要上传任何私人信息。
