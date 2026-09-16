# 自动跑消融实现

主要有以下4个任务需要跑
- trajectory alignment ：修改 model/sif3d_mod.py 中的 SIF3D模块，就是第一个阶段得到的 trans ，不要合并到这个motion里面来，但是在切割场景的时候还是需要使用到这个trans的，也就是motion不用这个trans进行初始化，直接就是是从padding motion开始。
- GRU smoothing ： 最后的模型输出不要使用GRU，使用一个替换的模型替换最后的输出
- no-gaze： 去掉gaze的模型输出
- Noisy gaze ：给这个gaze加上noisy，然后进行输入

## 运行实验
在实验之前将目前分支中的所有修改给保存了，后面切换回来保持不变
1、在执行每一个任务之前创建master的一个分支，要求将现在所有的修改都加上
2、创建完根据上面的任务要求修改这个代码，完整可以运行了之后，运行命令
```bash
    bash  
```

noise gaze
![alt text](image.png)


无gru使用transformer替代结果：470   548     141.5       167.9
最好结果：                   432    519     142.5   169.8
noise gaze                  426     549     142.1   170.6
no gaze                     665     899     156.8   184.5