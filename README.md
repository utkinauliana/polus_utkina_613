# Решение задачи Дирихле для уравнения Пуассона (вариант 1.1)

Уткина Ульяна Сергеевна, группа 613, ВМК МГУ. IBM Polus.

- `zadanie_1/` — исходная последовательная версия и OpenMP.
- `zadanie_2/` — декомпозиция, MPI.
- `zadanie_3/` — MPI+OpenMP.
- `zadanie_4/` — MPI+CUDA, версии с раздельным измерением этапов, проверка и Makefile.
- `report/` — итоговый отчёт и данные для графиков.

Ветвь `sequential` содержит исходную последовательную программу, ветвь `parallel` — все версии распараллеливания. Ветки и коммиты организованы при подготовке репозитория из сохранившихся исходных текстов; это не оригинальный журнал разработки на Polus.

## Сборка MPI+CUDA на Polus

```bash
cd zadanie_4
module load OpenMPI/4.0.0
make ARCH=sm_60 HOST_COMP=mpicc
make cpu
g++ -O2 -std=c++11 sequential_original_timed.cpp -o sequential_original_timed
```

Аргументы CUDA: `M N [fixed_steps=0] [delta=1e-10] [relative_tol=1e-10] [dump_prefix]`.
При fixed_steps=0 решение до сходимости. При fixed_steps>0 — замер фиксированного числа итераций.

Для исходной последовательной программы с таймерами порядок аргументов отличается:
`M N delta relative_tol fixed_steps`.

Пример на 2 GPU:

```bash
bsub -q short -n 2 -W 00:10 -gpu 'num=2:mode=exclusive_process' -R 'span[hosts=1]' -oo bench_gpu2.out -eo bench_gpu2.err mpirun -np 2 --bind-to core ./mpi_cuda 16560 16560 5
```

Большая сетка 16560 × 16560, 5 итераций, проверка до сходимости на 80 × 80. 
Исходные OUT/ERR-файлы реальных запусков передаются преподавателю в архиве отдельно.
