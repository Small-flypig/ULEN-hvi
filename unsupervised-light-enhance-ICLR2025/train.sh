



"""mymain.py"""

nohup env CUDA_VISIBLE_DEVICES=2 python mymain.py --save_folder weights/myU3D_noise1/ --logroot logs/myU3D_dark_noise1 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise1.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=2 python mymainh.py --save_folder weights/unetpriorh001hmasklow/ --logroot logs2/unetpriorh001hmasklow \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/train_unetpriorh001hmasklow.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=3 python mymain.py --save_folder weights/myU3D_noise_unet_prior++LOL/ --logroot logs/myU3D_dark_noise_unet_prior++LOL \
--data_train /data_share/zhh/ULEN/datalol/LOL/our485/low/ \
--data_val /data_share/zhh/ULEN/datalol/LOL/eval15/low/ \
--label_dir /data_share/zhh/ULEN/datalol/LOL/eval15/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_unet_prior++LOL.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=4 python mymain.py --save_folder weights/myU3D_noise_unetR/ --logroot logs/myU3D_dark_noise_unetR \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_unetR.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=3 python mymain3.py --save_folder weights/myU3D_noise_hvi_noLrgb/ --logroot logs/myU3D_dark_noise_hvi_noLrgb \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_noLrgb.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=5 python mymain3.py --save_folder weights/myU3D_noise_hvi_norecon/ --logroot logs/myU3D_dark_noise_hvi_norecon \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_norecon.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=4 python mymain3.py --save_folder weights/myU3D_noise_hvi2/ --logroot logs/myU3D_dark_noise_hvi2 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi2.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=4 python mymain3.py --save_folder weights/myU3D_noise_hvi_prior+/ --logroot logs/myU3D_dark_noise_hvi_prior+ \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_prior+.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=4 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+/ --logroot logs/myU3D_dark_noise_hvi_CIDnet+ \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--resume \
--resume_path /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/myU3D_noise_hvi_CIDnet/fortrain/epoch_100_full.pth \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=3 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+lrgb+/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+lrgb+ \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--resume \
--resume_path /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/myU3D_noise_hvi_CIDnet+nog+lrgb/fortrain/epoch_300_full.pth \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+lrgb+.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=5 python mymain4.py --save_folder weights/myU3D_noise_hvi_CIDnet+n2n+lrgb2/ --logroot logs/myU3D_noise_hvi_CIDnet+n2n+lrgb2 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+n2n+lrgb2.log 2>&1 &


CUDA_VISIBLE_DEVICES=3 python mymain3.py --save_folder weights/debug/ --logroot logs/debug \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6


nohup env CUDA_VISIBLE_DEVICES=3 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior2+hv/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior2+hv \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior2+hv.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=4 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=5 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1_130/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1_130 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--resume \
--resume_path /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1/fortrain/epoch_99_full.pth \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1_130.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=3 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1all/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1all \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1all.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=5 python mymain3n2n.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt+n2n/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt+n2n \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt+n2n.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=1 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=5 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1SS115/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1SS115 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--resume \
--resume_path /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S22/fortrain/epoch_115_full.pth \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1SS115.log 2>&1 &



nohup env CUDA_VISIBLE_DEVICES=2 python mymain3de.py --save_folder weights/Sde/ --logroot logs2/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1Sde \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1Sde.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=5 python mymain3n.py --save_folder weights/Sn/ --logroot logs2/Sn \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/Sn.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=4 python mymain3satn.py --save_folder weights/Satn/ --logroot logs2/Satn \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/Satn.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=5 python mymain3de.py --save_folder weights/S3de/ --logroot logs2/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S3de \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S3de.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=2 python mymain3sat.py --save_folder weights/Sat2/ --logroot logs2/Sat2 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/Sat2.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=5 python mymain3sat1.py --save_folder weights/Sat1/ --logroot logs2/Sat1 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/Sat1.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=5 python mymain3de.py --save_folder weights/Sgatede/ --logroot logs2/Sgatede \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--resume \
--resume_path /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/Sgate/fortrain/epoch_115_full.pth \
--light_patch 64 \
--lr 5e-6 >newlog/Sgatede.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=2 python mymain3.py --save_folder weights/Sgate2/ --logroot logs2/Sgate2 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/Sgate2.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=2 python mymain3.py --save_folder weights/Sgatedual/ --logroot logs2/Sgatedual \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/Sgatedual.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=5 python mymain.py --save_folder weights/Rcid/ --logroot logs2/Rcid \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/Rcid.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=2 python mymain3.py --save_folder weights/Sgate2/ --logroot logs2/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1Sgate2 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >newlog/train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1Sgate2.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=5 /data_share/zhh/miniconda3/envs/RR/bin/python \
  /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/mymain3hv.py \
  --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S_hvmask0/ \
  --logroot logs2/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S_hvmask0 \
  --data_train /data_share/zhh/ULEN/data/train/low/ \
  --data_val /data_share/zhh/ULEN/data/test/low/ \
  --label_dir /data_share/zhh/ULEN/data/test/high/ \
  --light_patch 64 \
  --lr 5e-6 \
  --hv_smooth_weight 0 > newlog/train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S_hvmask0.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=1 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gtp1SGEMgt05/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gtp1SGEMgt05 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gtp1SGEMgt05.log 2>&1 &



nohup env CUDA_VISIBLE_DEVICES=4 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1SFT/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1SFT \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1SFT.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=3 python mymain3n2n.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt+n2nSGEM2/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt+n2nSGEM2 \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt+n2nSGEM2.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=5 python mymain3.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt+US/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt+US \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt+US.log 2>&1 &

nohup env CUDA_VISIBLE_DEVICES=5 python mymainL.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt+USL/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+5gt+USL \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+5gt+USL.log 2>&1 &


nohup env CUDA_VISIBLE_DEVICES=2 python mymain3n2n.py --save_folder weights/myU3D_noise_hvi_CIDnet+nog+prior+n2n+S/ --logroot logs/myU3D_noise_hvi_CIDnet+nog+prior+n2n+S \
--data_train /data_share/zhh/ULEN/data/train/low/ \
--data_val /data_share/zhh/ULEN/data/test/low/ \
--label_dir /data_share/zhh/ULEN/data/test/high/ \
--light_patch 64 \
--lr 5e-6 >train_myU3D_noise_hvi_CIDnet+nog+prior+n2n+S.log 2>&1 &

--resume \
--resume_path /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/myU3D_noise_hvi_CIDnet+nog+prior3_2/fortrain/epoch_115_full.pth \

#试试在UAV数据集上训练
python priorq.py --input  /data_share/zhh/ULEN/data/test/low/0801.jpg --output_dir ./quadprior_out2




tensorboard --logdir='/data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/logs' --port=6056

tensorboard --logdir='/data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/logs2' --port=6078

tensorboard --logdir='/data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/mylog' --port=6045


python analysis_tools/extract_mask.py \
--input_dir /data_share/zhh/ULEN/data/test/low \
--output_dir /data_share/zhh/ULEN/result/u3dmask

###

CUDA_VISIBLE_DEVICES=5 python eval.py \
--data_test /data_share/zhh/ULEN/data/test/low \
--model  /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/myU3D_noise_unet_prior++/epoch_121.pth  \
--output_folder /data_share/zhh/ULEN/result/unetprior01

CUDA_VISIBLE_DEVICES=4 python eval.py \
--data_test /data_share/zhh/ULEN/datalol/LOL/eval15/low \
--model  /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/myU3D_noise_unet_prior++LOL/epoch_49.pth  \
--output_folder /data_share/zhh/ULEN/datalol/unet


###hvi eval

CUDA_VISIBLE_DEVICES=4 python evalh.py \
--data_test /data_share/zhh/ULEN/data/test/low \
--model /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/unetpriorh001hmask/epoch_125.pth \
--output_folder /data_share/zhh/ULEN/myresult/unetpriorhhmak

CUDA_VISIBLE_DEVICES=5 python evalhvi_n2n.py \
--data_test /data_share/zhh/ULEN/data/test/low \
--model  /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/Satn/epoch_92.pth  \
--output_folder /data_share/zhh/ULEN/myresult/satn


CUDA_VISIBLE_DEVICES=1 python evalhvi.py \
--data_test /data_share/zhh/ULEN/data/test/low \
--model  /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/Sgate/epoch_285.pth  \
--output_folder /data_share/zhh/ULEN/myresult/gate


CUDA_VISIBLE_DEVICES=1 python measure.py 
nohup env CUDA_VISIBLE_DEVICES=6 python measure.py >measure2.txt 2>&1 &




CUDA_VISIBLE_DEVICES=1 python eval.py \
--data_test /home/zhh/semantic/day2night/degradation-estimation-network/test3_selective/clean_dark \
--model  /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/LOLv1_test.pth  \
--output_folder /home/zhh/ULE_noise/unsupervised-light-enhance-ICLR2025/dark




python haar_dwt.py \
  --input /home/zhh/img2img/img2img-turbo/testS2/0801.jpg \
  --out_dir ./dwt_vis

python denoise.py \
  --input_dir /data_share/zhh/ULEN/result/n2n/gt1 \
  --output_dir /data_share/zhh/ULEN/result/n2n/gt1denoise



python /data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/linear_amplify_image.py \
  --input_dir /data_share/zhh/ULEN/result/hvi_cidnet+nog+n2nlrgb2/noise \
  --output_dir /data_share/zhh/ULEN/result/hvi_cidnet+nog+n2nlrgb2/noise_h \
  --mode auto


python r.py \
  --input /data_share/zhh/ULEN/data/test/low \
  --output /data_share/zhh/ULEN/data/test/R

python changeL.py --input_dir /data_share/zhh/ULEN/result/n2n/gt1 --output_dir /data_share/zhh/ULEN/result/n2n/gt1denoise

CUDA_VISIBLE_DEVICES=2 python measure.py

