

import wandb
wandb.init(project="Cylinder3D-MTD")

 # 定义child数量
    num_children = len(ckpt_paths)
    #初始化统计字典
    child_choose_counts = {i: 0 for i in range(num_children)}   # 每个 child 被选次数
    child_infer_time   = {i: 0.0 for i in range(num_children)}  # 每个 child 累计推理时间（秒）
    child_ci_sum       = {i: 0.0 for i in range(num_children)}  # 每个 child 的 Ci 总和
    child_ci_count     = {i: 0   for i in range(num_children)}  # 每个 child 的 Ci 计数



          # ------- log 到 wandb -------
            wandb.log({
                "mtd/frame": i_iter_demo,
                "mtd/selected_child": best_idx_int + 1,
                "mtd/Ci_selected": ci_value,
                "mtd/inference_time_s": elapsed,
            })

        # ---------------------------------------------------------
        # ==========   W&B 柱状图：child 选择次数   ===============
        # ---------------------------------------------------------
        try:
            table_data = [
                [f"Child {i+1}", child_choose_counts[i]] for i in range(num_children)
            ]
            table = wandb.Table(data=table_data, columns=["child", "chosen_count"])
            bar_plot = wandb.plot.bar(
                table,
                "child",
                "chosen_count",
                title="MTD: child selection counts"
            )
            wandb.log({"mtd/child_selection_bar": bar_plot})
        except Exception as e:
            print("W&B bar plot failed:", e)

        print("====================================================\n")

