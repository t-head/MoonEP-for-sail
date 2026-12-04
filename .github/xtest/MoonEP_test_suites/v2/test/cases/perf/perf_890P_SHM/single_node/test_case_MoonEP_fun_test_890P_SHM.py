metadata = dict(
    name="test_ppu_MoonEP_890P_SHM_fun_test",
    creator="MoonEP CI",
)

labels = ["MoonEP_perf", "daily"]

work_root = "MoonEP"
case_name = "test_ppu_MoonEP_890P_SHM_fun_test"
command = "python tests/run_all_tests.py"
num_pernode = 8
pipeline = [
    dict(type="MoonEP_perf.BenchCommSingleRunner",
        case_name=case_name,
        work_root=work_root,
        num_pernode=num_pernode,
        mpi_command=command
        ),
    dict(
        type="MoonEP_perf.MoonEPDataCollector",
        category="MoonEP_perf",
    ),
    dict(
        type='ppu.UploadResult',
        suite="MoonEP",
        category="fun_test",
        run_type="performance",
    ),
]
