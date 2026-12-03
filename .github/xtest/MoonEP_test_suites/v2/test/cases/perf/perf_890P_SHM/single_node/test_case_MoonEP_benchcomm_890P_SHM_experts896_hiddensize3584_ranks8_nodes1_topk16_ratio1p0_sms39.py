metadata = dict(
    name="test_ppu_benchcomm_890P_SHM_experts896_hiddensize3584_ranks8_nodes1_topk16_ratio1p0_sms39",
    creator="xuyinxin.xyx@alibaba-inc.com",
)

labels = ["MoonEP_perf", "daily"]

work_root = "MoonEP"
case_name = "test_ppu_benchcomm_890P_SHM_experts896_hiddensize3584_ranks8_nodes1_topk16_ratio1p0_sms39"
command = 'torchrun --nnodes="${NNODES}" --node_rank="${NODE_RANK}" --nproc_per_node=8 --master_addr=172.17.0.10 --master_port 34567 -m benchmarks.bench_comm --ep ${EP_SIZE} --experts 896 --hidden 3584 --topk 16 --unbalance-ratio 1.0 --num-sms 39 --warmup 20'
pipeline = [
    dict(type="MoonEP_perf.BenchCommSingleRunner",
        case_name=case_name,
        work_root=work_root,
        mpi_command=command
        ),
    dict(
        type="MoonEP_perf.MoonEPDataCollector",
        category="MoonEP_perf",
    ),
    dict(
        type='ppu.UploadResult',
        suite="MoonEP",
        category="perf_test",
        run_type="performance",
        product="btv1.1",
    ),
]
