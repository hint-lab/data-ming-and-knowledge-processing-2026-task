在本次实验中遇到了许多困难，诸如代码无法运行，跑数据时间过长的问题，我最后都能够一一解决。

一开始使用的25年代码，运行一次时间特别长，一个多小时才跑完第一轮，查看显存占用特别低只有百分之二三十，说明几乎没在跑，也没查出原因。
于是使用26年的新代码，需要改动几处才能跑。
第一处：输出目录
# 原 run_lab.py 第 168 行
args.output_dir.mkdir(parents=True, exist_ok=False)

# 改后
args.output_dir = unique_dir(args.output_dir)   # 重名自动加 _2 / _3
args.output_dir.mkdir(parents=True)
print(f"输出目录: {args.output_dir}", flush=True)

原代码同一个--output-dir只能成功一次，第二次运行就会崩溃。不改会导致，先跑成功一次，留下一个目录，再跑就会出FileExistsError。

第二处：线程数
# 原 run_lab.py 第 225 行
torch.set_num_threads(2)

# 改后
torch.set_num_threads(min(8, os.cpu_count() or 1))
原固定为2，我的电脑是32线程，等于只用了1/16的cpu。改成8后单轮只要3.4秒，全程从4分钟降到71秒。

在本次实验中，我学会了根据硬件条件不同，对代码进行改动来优化增加效率。