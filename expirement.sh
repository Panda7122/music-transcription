#!/bin/bash
pyenv shell beatit

# 定義要嘗試的數值列表
VALUES="1 5 10 20 30"

for onset in $VALUES
do
    for silence in $VALUES
    do
        for beat in $VALUES
        do
            for downbeat in $VALUES
            do
                # 為了方便查看進度，印出當前執行的參數
                echo "Running: Onset=$onset, Silence=$silence, Beat=$beat, Downbeat=$downbeat"

                python3 train_cnn.py \
                    --onset_positive_weight $onset \
                    --silence_positive_weight $silence \
                    --beat_positive_weight $beat \
                    --downbeat_positive_weight $downbeat \
                    --learning_rate 0.0001 \
                    --epoch 40 \
                    --save_dir ./result_cnn_${onset}_${silence}_${beat}_${downbeat}
            done
        done
    done
done