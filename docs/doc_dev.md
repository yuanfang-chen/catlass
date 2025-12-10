文档：cann-catlass.vercel.app
本项目的文档分为两部分：
- docs/**/*.md部分，为 CATLASS 项目的介绍， 使用 mkdocs 编译
- doxygen 部分，为从 CATLASS 项目头文件中提取的 API 文档，使用 doxygen 编译
    - 在 i7-10700 32G 环境下，编译 doxygen 部分需要约 30s9 彼此毛铺 V 型一直【】、，。、- 第二部分以 iframe 形式嵌入第一部分的 api 页面。
若需编写文档，安装如下依赖：
mkdocs 
mkdocs-material
doxygen

编译文档
bash build_doc.sh build
bash build_doc.sh preview
