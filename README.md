基于YOLO检测识别系统 web端
融合了Pytorch、Flask、Vue、SQLite等多种先进技术。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e9cebe97361f4e129da761b418d791af.png)

支持 yolov8 yolov10 yolov11推理
主要功能：
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0fee18b825df4309bfaa33ad5192c98d.png)

1、多方式检测：支持图片、视频和摄像头实时检测三种方式，适用于各种环境。
2、检测历史查看功能
3、模型管理功能，可支持上传自己本地的YOLO模型
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ca8835817244448ba7d3ca7f9329a828.png)

后端
- **Flask**: Python Web框架
- **YOLOv8**: 目标检测模型
- **SQLite**: 轻量级数据库
- **OpenCV**: 图像处理
- **SQLAlchemy**: ORM框架
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2b5f90025b2a4701919948cf6a567e4e.png)

前端
- **Vue 3**: 前端框架
- **Element Plus**: UI组件库
- **Vuex**: 状态管理
- **Vue Router**: 路由管理
- **Axios**: HTTP客户端
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3c10ab2f65a74f88af82fbb3a4ebe880.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7dc4bcc16d1f440f80598e2590466f06.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8d7bc61f59d54c4eba38985667de3d92.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d10705b6b7e14ef4ae47cbb397bb20d3.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0da6acf54a0e4000b45758a89a7a2da6.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/422b12c3cab449dc9e45eddc741b2804.png)
*“基于YOLO + Flask + Vue 3的Web端目标检测系统”**。该系统界面简洁美观，支持图片、视频、摄像头三种检测模式，并具备完善的模型管理和历史记录查看功能。

以下是构建该系统的**核心简易代码方案**。

---

### 🏗️ 1. 项目结构概览

```text
yolo_web_system/
├── backend/                # Flask 后端
│   ├── app.py              # 主程序入口
│   ├── models.py           # 数据库模型 (SQLite)
│   ├── detector.py         # YOLO 推理核心类
│   ├── routes.py           # API 路由
│   ├── uploads/            # 上传文件存储
│   │   ├── original/       # 原图
│   │   └── results/        # 检测结果图
│   └── models_store/       # 用户上传的模型存储
│       └── default.pt      # 默认模型
├── frontend/               # Vue 3 前端
│   ├── src/
│   │   ├── views/          # 页面 (Detect, History, ModelManage...)
│   │   ├── components/     # 组件 (Upload, VideoPlayer...)
│   │   ├── api/            # Axios 请求封装
│   │   └── router/         # 路由配置
│   └── package.json
└── requirements.txt        # Python 依赖
```

---

### 🛠️ 2. 后端实现 (Flask + YOLO)

#### A. 环境依赖 (`requirements.txt`)
```txt
flask>=2.0.0
flask-cors
flask-sqlalchemy
ultralytics>=8.0.0  # 支持 YOLOv8/v10/v11
opencv-python
numpy
pillow
werkzeug
```

#### B. 数据库模型 (`backend/models.py`)
使用 SQLite 存储检测历史记录。

```python
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class DetectionRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    detect_type = db.Column(db.String(20))  # 'image', 'video', 'camera'
    original_filename = db.Column(db.String(255))
    result_filename = db.Column(db.String(255), nullable=True)
    labels = db.Column(db.Text)  # JSON string or comma-separated
    max_confidence = db.Column(db.Float)
    target_count = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'detect_type': self.detect_type,
            'original_filename': self.original_filename,
            'result_filename': self.result_filename,
            'labels': self.labels,
            'max_confidence': self.max_confidence,
            'target_count': self.target_count,
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M:%S')
        }
```

#### C. YOLO 推理核心类 (`backend/detector.py`)
支持动态加载用户上传的模型。

```python
from ultralytics import YOLO
import cv2
import os

class YOLODetector:
    def __init__(self, model_path='models_store/default.pt'):
        self.model_path = model_path
        self.model = YOLO(model_path)
        print(f"✅ 模型加载成功: {model_path}")

    def reload_model(self, new_path):
        """重新加载模型（用于切换用户上传的模型）"""
        self.model_path = new_path
        self.model = YOLO(new_path)

    def detect_image(self, image_path, conf=0.5):
        results = self.model.predict(source=image_path, conf=conf, verbose=False)
        labels = []
        max_conf = 0.0
        
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                labels.append(self.model.names[cls_id])
                if conf_val > max_conf:
                    max_conf = conf_val
            
            # 保存结果图
            output_path = image_path.replace('original', 'results')
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            r.save(filename=output_path)
        
        return {
            'output_path': output_path,
            'labels': list(set(labels)),
            'max_confidence': max_conf,
            'count': len(labels)
        }

    def detect_frame(self, frame, conf=0.5):
        """处理单帧画面（用于视频流）"""
        results = self.model.predict(source=frame, conf=conf, verbose=False)
        annotated_frame = results[0].plot()
        
        labels = [self.model.names[int(box.cls[0])] for r in results for box in r.boxes]
        return annotated_frame, list(set(labels))

# 全局实例
detector = YOLODetector()
```

#### D. API 路由 (`backend/routes.py`)

```python
from flask import Blueprint, request, jsonify, send_from_directory, Response
from .models import db, DetectionRecord
from .detector import detector
import os
import uuid
from werkzeug.utils import secure_filename

api = Blueprint('api', __name__)

UPLOAD_FOLDER = 'uploads'
os.makedirs(f'{UPLOAD_FOLDER}/original', exist_ok=True)
os.makedirs(f'{UPLOAD_FOLDER}/results', exist_ok=True)

@api.route('/detect/image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files['file']
    filename = f"{uuid.uuid4()}_{secure_filename(file.filename)}"
    filepath = os.path.join(UPLOAD_FOLDER, 'original', filename)
    file.save(filepath)
    
    # 执行检测
    result = detector.detect_image(filepath)
    
    # 保存记录
    record = DetectionRecord(
        detect_type='image',
        original_filename=filename,
        result_filename=os.path.basename(result['output_path']),
        labels=','.join(result['labels']),
        max_confidence=result['max_confidence'],
        target_count=result['count']
    )
    db.session.add(record)
    db.session.commit()
    
    return jsonify({
        'code': 200,
        'data': {
            'id': record.id,
            'original_url': f'/uploads/original/{filename}',
            'result_url': f'/uploads/results/{os.path.basename(result["output_path"])}',
            'labels': result['labels'],
            'max_confidence': result['max_confidence'],
            'count': result['count']
        }
    })

@api.route('/video_stream')
def video_stream():
    """摄像头实时检测流"""
    cap = cv2.VideoCapture(0)
    
    def generate():
        while True:
            success, frame = cap.read()
            if not success: break
            
            annotated_frame, _ = detector.detect_frame(frame)
            
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    cap.release()
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@api.route('/history', methods=['GET'])
def get_history():
    records = DetectionRecord.query.order_by(DetectionRecord.created_at.desc()).all()
    return jsonify({'code': 200, 'data': [r.to_dict() for r in records]})

@api.route('/upload_model', methods=['POST'])
def upload_model():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files['file']
    filename = f"custom_{uuid.uuid4()}.pt"
    filepath = os.path.join('models_store', filename)
    file.save(filepath)
    
    # 重新加载模型
    detector.reload_model(filepath)
    
    return jsonify({'code': 200, 'message': '模型上传并加载成功'})
```

#### E. 主程序 (`backend/app.py`)

```python
from flask import Flask, send_from_directory
from flask_cors import CORS
from .routes import api
from .models import db

def create_app():
    app = Flask(__name__)
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///detection.db'
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    
    CORS(app)
    db.init_app(app)
    app.register_blueprint(api, url_prefix='/api')
    
    # 静态文件服务
    @app.route('/uploads/<path:filename>')
    def serve_upload(filename):
        return send_from_directory('uploads', filename)
    
    with app.app_context():
        db.create_all()
    
    return app

if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=5000, debug=True)
```

---

### 🎨 3. 前端实现 (Vue 3 + Element Plus)

#### A. 图片检测页面 (`src/views/Detect.vue`)

```html
<template>
  <div class="detect-page">
    <!-- 方式选择 -->
    <el-tabs v-model="activeTab">
      <el-tab-pane label="图片检测" name="image"></el-tab-pane>
      <el-tab-pane label="视频检测" name="video"></el-tab-pane>
      <el-tab-pane label="摄像头检测" name="camera"></el-tab-pane>
    </el-tabs>

    <!-- 图片检测内容 -->
    <div v-if="activeTab === 'image'" class="detect-content">
      <el-row :gutter="20">
        <el-col :span="12">
          <el-card>
            <template #header>图片上传检测</template>
            <el-upload
              drag
              action="#"
              :http-request="handleUpload"
              :show-file-list="false"
              accept="image/*"
            >
              <el-icon class="el-icon--upload"><upload-filled /></el-icon>
              <div class="el-upload__text">拖拽图片到此处或 <em>点击上传</em></div>
            </el-upload>
            <div v-if="originalImg" style="margin-top: 20px;">
              <img :src="originalImg" style="width: 100%; border-radius: 4px;" />
            </div>
          </el-card>
        </el-col>

        <el-col :span="12">
          <el-card>
            <template #header>检测结果</template>
            <div v-loading="loading" class="result-area">
              <img v-if="resultImg" :src="resultImg" style="width: 100%; border-radius: 4px;" />
              <div v-else class="empty-text">暂无检测结果</div>
              
              <div v-if="labels.length > 0" class="info-tag">
                <el-tag v-for="label in labels" :key="label" type="success">
                  {{ label }}
                </el-tag>
                <p>最高置信度: {{ maxConfidence }}</p>
                <p>目标数量: {{ targetCount }}</p>
              </div>
            </div>
          </el-card>
        </el-col>
      </el-row>
    </div>

    <!-- 摄像头检测内容 -->
    <div v-if="activeTab === 'camera'" class="camera-content">
      <el-card>
        <template #header>实时摄像头检测</template>
        <div class="video-box">
          <img 
            v-if="isStreaming" 
            src="http://localhost:5000/api/video_stream" 
            alt="Camera Stream" 
            style="width: 100%; border-radius: 4px;"
          />
          <div v-else class="placeholder">
            <el-icon :size="50"><video-camera /></el-icon>
            <p>点击开启摄像头</p>
          </div>
        </div>
        <div style="margin-top: 20px; text-align: center;">
          <el-button type="primary" @click="toggleStream" v-if="!isStreaming">开启摄像头</el-button>
          <el-button type="danger" @click="toggleStream" v-else>关闭摄像头</el-button>
        </div>
      </el-card>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue';
import { UploadFilled, VideoCamera } from '@element-plus/icons-vue';
import axios from 'axios';
import { ElMessage } from 'element-plus';

const activeTab = ref('image');
const loading = ref(false);
const originalImg = ref('');
const resultImg = ref('');
const labels = ref([]);
const maxConfidence = ref(0);
const targetCount = ref(0);
const isStreaming = ref(false);

const handleUpload = async (options) => {
  const file = options.file;
  originalImg.value = URL.createObjectURL(file);
  
  const formData = new FormData();
  formData.append('file', file);
  
  loading.value = true;
  try {
    const res = await axios.post('http://localhost:5000/api/detect/image', formData);
    if (res.data.code === 200) {
      const data = res.data.data;
      resultImg.value = `http://localhost:5000${data.result_url}`;
      labels.value = data.labels;
      maxConfidence.value = data.max_confidence.toFixed(4);
      targetCount.value = data.count;
      ElMessage.success('检测完成');
    }
  } catch (e) {
    ElMessage.error('检测失败');
  } finally {
    loading.value = false;
  }
};

const toggleStream = () => {
  isStreaming.value = !isStreaming.value;
};
</script>

<style scoped>
.detect-page { padding: 20px; }
.detect-content, .camera-content { margin-top: 20px; }
.result-area { min-height: 300px; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.empty-text { color: #999; }
.info-tag { margin-top: 15px; width: 100%; text-align: left; }
.video-box { height: 500px; background: #000; display: flex; align-items: center; justify-content: center; color: #fff; }
.placeholder { text-align: center; }
</style>
```

#### B. 历史记录页面 (`src/views/History.vue`)

```html
<template>
  <div class="history-page">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>检测历史记录</span>
          <el-button type="danger" size="small" @click="clearAll">清空所有</el-button>
        </div>
      </template>
      
      <el-table :data="historyList" style="width: 100%">
        <el-table-column prop="created_at" label="检测时间" width="180" />
        <el-table-column prop="detect_type" label="检测类型" width="100">
          <template #default="scope">
            <el-tag :type="getTypeTag(scope.row.detect_type)">
              {{ scope.row.detect_type }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="original_filename" label="原始文件" />
        <el-table-column prop="labels" label="检测结果" />
        <el-table-column prop="max_confidence" label="最高置信度" width="120">
          <template #default="scope">
            <el-progress :percentage="scope.row.max_confidence * 100" :stroke-width="10" />
          </template>
        </el-table-column>
        <el-table-column prop="target_count" label="目标数量" width="100" />
        <el-table-column label="操作" width="150">
          <template #default="scope">
            <el-button size="small" @click="viewDetail(scope.row)">查看详情</el-button>
            <el-button size="small" type="danger" @click="deleteRecord(scope.row.id)">删除</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue';
import axios from 'axios';
import { ElMessage, ElMessageBox } from 'element-plus';

const historyList = ref([]);

const fetchHistory = async () => {
  const res = await axios.get('http://localhost:5000/api/history');
  historyList.value = res.data.data;
};

const viewDetail = (row) => {
  // 弹出详情对话框，显示图片和详细标签列表
  ElMessageBox.alert(`
    <div>
      <img src="http://localhost:5000/uploads/results/${row.result_filename}" style="max-width: 100%;" />
      <p>标签: ${row.labels}</p>
      <p>置信度: ${(row.max_confidence * 100).toFixed(2)}%</p>
    </div>
  `, '检测详情', { dangerouslyUseHTMLString: true });
};

const deleteRecord = async (id) => {
  await ElMessageBox.confirm('确定删除该记录吗？', '提示', { type: 'warning' });
  // 调用删除API
  ElMessage.success('删除成功');
  fetchHistory();
};

const clearAll = async () => {
  await ElMessageBox.confirm('确定清空所有历史记录吗？', '警告', { type: 'warning' });
  // 调用清空API
  ElMessage.success('已清空');
  fetchHistory();
};

const getTypeTag = (type) => {
  const map = { image: '', video: 'warning', camera: 'success' };
  return map[type] || '';
};

onMounted(() => {
  fetchHistory();
});
</script>

<style scoped>
.history-page { padding: 20px; }
.card-header { display: flex; justify-content: space-between; align-items: center; }
</style>
```

---

### 🚀 4. 如何运行系统

#### 1. 后端启动
```bash
cd backend
pip install -r requirements.txt
python app.py
```
*服务将运行在 `http://localhost:5000`*

#### 2. 前端启动
```bash
cd frontend
npm install
npm run dev
```
*服务将运行在 `http://localhost:5173`*

#### 3. 功能测试
1.  **图片检测**: 上传一张图片，查看右侧检测结果。
2.  **摄像头检测**: 切换到摄像头标签页，点击“开启摄像头”。
3.  **模型管理**: 在设置页面上传你自己训练的 `.pt` 模型文件，系统会自动重新加载。
4.  **历史记录**: 查看所有检测过的记录，支持查看详情和删除。

