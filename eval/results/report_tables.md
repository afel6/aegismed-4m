# Report tables

Written by eval/run_all_benchmarks.py from eval/results.

## readmission_flat.json

| clinic | auroc | f1 | f1_all_positive | n_train | n_test | n_test_pos | positive_rate | seed | test_share | data | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clinic_A | 0.7724517906336088 | 0.36 | 0.1986754966887417 | 437 | 136 | 15 | 0.11029411764705882 | 42 | 0.25 | synthetic |  |
| Clinic_B | 0.6121794871794872 | 0.32558139534883723 | 0.3023255813953488 | 438 | 146 | 26 | 0.1780821917808219 | 42 | 0.25 | synthetic |  |

## rdl_graph.json

| clinic | auroc | f1 | f1_all_positive | n_train | n_test | n_test_pos | positive_rate | seed | test_share | data | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clinic_A | 0.6264462809917355 | 0.15384615384615385 | 0.1986754966887417 | 437 | 136 | 15 | 0.11029411764705882 | 42 | 0.25 | synthetic |  |
| Clinic_B | 0.5419871794871794 | 0.2807017543859649 | 0.3023255813953488 | 438 | 146 | 26 | 0.1780821917808219 | 42 | 0.25 | synthetic |  |

## ragas_vanilla.json

| metric | value |
| --- | --- |
| faithfulness | 0.9644444444444444 |
| answer_relevancy | 0.7951956792369927 |
| context_precision | 0.9527777776825 |
| other_clinic_passages | 4 |

## ragas_aegismed.json

| metric | value |
| --- | --- |
| faithfulness | 0.961111111111111 |
| answer_relevancy | 0.8330858395821142 |
| context_precision | 0.9388888887976389 |
| other_clinic_passages | 0 |

## sql_accuracy.json

| metric | value |
| --- | --- |
| execution_accuracy | 1.0 |
| questions | 20 |

## vision_accuracy.json

| metric | value |
| --- | --- |
| benchmark | vision_accuracy |
| field_definition | A field is patient_ref, report_date (ISO string or null), or the value and the unit of each biomarker named in the ground truth (NAME.value, NAME.unit). Values match within 1e-9; everything else matches exactly. tenant_id is not scored: the caller gives it, it comes from the context, not from the image. |
| accuracy_denominator | field_accuracy = correct fields / all truth fields of all images; a failed image counts every one of its fields as wrong. |
| latency_note | The clock is read around each parse call; mean and median cover parsed images only, failed images are listed with their own latency. |
| n_images | 10 |
| methods | {"VLM_NIM": {"method": "VLM_NIM", "model": "nvidia/nemotron-3.5-super-vl-120b-a12b", "n_images": 10, "n_failed": 0, "fields_total": 114, "fields_correct": 114, "field_accuracy": 1.0, "latency_ms": {"n": 10, "mean": 16980.04492999753, "median": 13485.92335000285}, "images": [{"file": "lab_01.png", "latency_ms": 13762.564999982715, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_02.png", "latency_ms": 25833.304100000532, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_03.png", "latency_ms": 13209.281700022984, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_04.png", "latency_ms": 18511.16659998661, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_05.png", "latency_ms": 7932.48630000744, "fields": 8, "correct": 8, "wrong": [], "extra_biomarkers": []}, {"file": "lab_06.png", "latency_ms": 17406.86249997816, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_07.png", "latency_ms": 45658.047700009774, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_08.png", "latency_ms": 9664.530599984573, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_09.png", "latency_ms": 7839.074599993182, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_10.png", "latency_ms": 9983.130200009327, "fields": 10, "correct": 10, "wrong": [], "extra_biomarkers": []}]}, "OCR_LLM": {"method": "OCR_LLM", "model": "RapidOCR + nvidia/nemotron-3.5-super-vl-120b-a12b", "n_images": 10, "n_failed": 0, "fields_total": 114, "fields_correct": 114, "field_accuracy": 1.0, "latency_ms": {"n": 10, "mean": 3047.1251700015273, "median": 2951.3956000009784}, "images": [{"file": "lab_01.png", "latency_ms": 2878.921299998183, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_02.png", "latency_ms": 2805.198400019435, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_03.png", "latency_ms": 3140.178500005277, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_04.png", "latency_ms": 2893.3550999790896, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_05.png", "latency_ms": 2847.9721000185236, "fields": 8, "correct": 8, "wrong": [], "extra_biomarkers": []}, {"file": "lab_06.png", "latency_ms": 2951.3377000112087, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_07.png", "latency_ms": 3701.362899999367, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_08.png", "latency_ms": 3034.808799973689, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_09.png", "latency_ms": 3266.663400019752, "fields": 12, "correct": 12, "wrong": [], "extra_biomarkers": []}, {"file": "lab_10.png", "latency_ms": 2951.4534999907482, "fields": 10, "correct": 10, "wrong": [], "extra_biomarkers": []}]}} |
| run | {"git_commit": "45bdef09af059429035bdf90c960588f643b8d62", "git_dirty": true, "timestamp_utc": "2026-12-03T19:15:59Z", "mode": "CLOUD_NIM", "ocr_engine_warmed_before_timing": true} |

## atlaskv_cloud.json

| metric | value |
| --- | --- |
| benchmark | atlaskv_cloud |
| name | AtlasKV-inspired (AtlasKV-lite) |
| vram_measured | false |
| kaggle_kv_cache_experiment | dropped |
| note | No VRAM was measured. The Kaggle KV-cache experiment was dropped: the triples go into the prompt as text, no key-value cache is trained or injected. 'full' = every triple within HOPS hops; the prompt builder cuts the knowledge block to MAX_PROMPT_CHARS, so sent_chars is what reached the model. |
| model | nvidia/nemotron-3.5-super-vl-120b-a12b |
| mode | CLOUD_NIM |
| hops | 2 |
| top_k | 12 |
| max_prompt_chars | 7000 |
| n_triples | 50000 |
| n_questions | 20 |
| build_ms | 1697.8986999893095 |
| summary | {"pruned": {"triples": {"mean": 12, "median": 12.0}, "chars": {"mean": 794.35, "median": 799.0}, "sent_chars": {"mean": 1384.55, "median": 1388.5}, "latency_ms": {"n": 20, "mean": 1054.8340450026444, "median": 1031.810000014957}, "n_failed": 0}, "full": {"triples": {"mean": 4556.6, "median": 4295.5}, "chars": {"mean": 277358.45, "median": 263267.5}, "sent_chars": {"mean": 6795.5, "median": 6990.0}, "latency_ms": {"n": 20, "mean": 1852.6021400015452, "median": 1951.7559000087203}, "n_failed": 0}} |
| questions | [{"id": "kq01", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 843, "sent_chars": 1452, "latency_ms": 1027.0093000144698, "reply_chars": 287}, "full": {"triples": 6300, "chars": 381953, "sent_chars": 6989, "latency_ms": 3302.5522000098135, "reply_chars": 655}}, {"id": "kq02", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 780, "sent_chars": 1369, "latency_ms": 1189.6970999951009, "reply_chars": 254}, "full": {"triples": 11946, "chars": 730509, "sent_chars": 6988, "latency_ms": 957.6545000018086, "reply_chars": 165}}, {"id": "kq03", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 838, "sent_chars": 1436, "latency_ms": 1071.19600000442, "reply_chars": 370}, "full": {"triples": 7084, "chars": 439784, "sent_chars": 6990, "latency_ms": 2079.2510000173934, "reply_chars": 868}}, {"id": "kq04", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 774, "sent_chars": 1368, "latency_ms": 884.0649000194389, "reply_chars": 205}, "full": {"triples": 5345, "chars": 312791, "sent_chars": 6990, "latency_ms": 2222.2046999959275, "reply_chars": 666}}, {"id": "kq05", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 651, "sent_chars": 1231, "latency_ms": 917.7024999808054, "reply_chars": 96}, "full": {"triples": 47, "chars": 2496, "sent_chars": 3076, "latency_ms": 1098.9315999904647, "reply_chars": 129}}, {"id": "kq06", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 841, "sent_chars": 1401, "latency_ms": 973.387800011551, "reply_chars": 207}, "full": {"triples": 4296, "chars": 256284, "sent_chars": 6998, "latency_ms": 1352.6526999776252, "reply_chars": 223}}, {"id": "kq07", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 845, "sent_chars": 1452, "latency_ms": 753.8951999740675, "reply_chars": 142}, "full": {"triples": 6004, "chars": 374610, "sent_chars": 6995, "latency_ms": 1330.765099992277, "reply_chars": 226}}, {"id": "kq08", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 812, "sent_chars": 1410, "latency_ms": 1072.2771000000648, "reply_chars": 330}, "full": {"triples": 1423, "chars": 84929, "sent_chars": 6983, "latency_ms": 1017.0486000133678, "reply_chars": 283}}, {"id": "kq09", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 773, "sent_chars": 1352, "latency_ms": 864.26709999796, "reply_chars": 172}, "full": {"triples": 2510, "chars": 156954, "sent_chars": 6997, "latency_ms": 902.4315999995451, "reply_chars": 82}}, {"id": "kq10", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 791, "sent_chars": 1376, "latency_ms": 1081.7957000108436, "reply_chars": 300}, "full": {"triples": 3582, "chars": 216157, "sent_chars": 6991, "latency_ms": 1920.4053000139538, "reply_chars": 601}}, {"id": "kq11", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 765, "sent_chars": 1362, "latency_ms": 1539.9689999758266, "reply_chars": 379}, "full": {"triples": 6434, "chars": 380025, "sent_chars": 6987, "latency_ms": 3260.4085999773815, "reply_chars": 874}}, {"id": "kq12", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 762, "sent_chars": 1350, "latency_ms": 1331.3406000088435, "reply_chars": 319}, "full": {"triples": 4005, "chars": 248461, "sent_chars": 6989, "latency_ms": 2505.2596000023186, "reply_chars": 694}}, {"id": "kq13", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 850, "sent_chars": 1460, "latency_ms": 1358.840600005351, "reply_chars": 272}, "full": {"triples": 6033, "chars": 373481, "sent_chars": 6988, "latency_ms": 1983.1065000034869, "reply_chars": 496}}, {"id": "kq14", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 729, "sent_chars": 1320, "latency_ms": 1009.2798999976367, "reply_chars": 207}, "full": {"triples": 3319, "chars": 203993, "sent_chars": 6995, "latency_ms": 2725.4239000030793, "reply_chars": 740}}, {"id": "kq15", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 765, "sent_chars": 1327, "latency_ms": 850.3179999825079, "reply_chars": 85}, "full": {"triples": 4596, "chars": 267772, "sent_chars": 6984, "latency_ms": 1387.801800010493, "reply_chars": 350}}, {"id": "kq16", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 861, "sent_chars": 1468, "latency_ms": 1036.6107000154443, "reply_chars": 305}, "full": {"triples": 7889, "chars": 478512, "sent_chars": 6994, "latency_ms": 1672.7786999836098, "reply_chars": 593}}, {"id": "kq17", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 651, "sent_chars": 1193, "latency_ms": 898.0459000158589, "reply_chars": 70}, "full": {"triples": 849, "chars": 52723, "sent_chars": 6993, "latency_ms": 768.8631000055466, "reply_chars": 51}}, {"id": "kq18", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 866, "sent_chars": 1467, "latency_ms": 1196.0710000130348, "reply_chars": 178}, "full": {"triples": 898, "chars": 59200, "sent_chars": 6997, "latency_ms": 2186.366000009002, "reply_chars": 677}}, {"id": "kq19", "tenant_id": "Clinic_A", "pruned": {"triples": 12, "chars": 883, "sent_chars": 1492, "latency_ms": 1257.0848000177648, "reply_chars": 295}, "full": {"triples": 4295, "chars": 265974, "sent_chars": 6997, "latency_ms": 2234.0939000132494, "reply_chars": 747}}, {"id": "kq20", "tenant_id": "Clinic_B", "pruned": {"triples": 12, "chars": 807, "sent_chars": 1405, "latency_ms": 783.8277000118978, "reply_chars": 157}, "full": {"triples": 4277, "chars": 260561, "sent_chars": 6989, "latency_ms": 2144.0434000105597, "reply_chars": 977}}] |
| run | {"git_commit": "45bdef09af059429035bdf90c960588f643b8d62", "git_dirty": true, "timestamp_utc": "2026-12-03T19:19:20Z"} |

## kg_triples.json

| metric | value |
| --- | --- |
| total | 50000 |
| per_predicate | {"associates_gene": 12623, "causes_side_effect": 32332, "palliates": 390, "presents_symptom": 3357, "resembles": 543, "treats": 755} |
| distinct_subjects | 1242 |
| distinct_objects | 8948 |
| sources | ["hetionet-v1.0"] |
| path | data/med_triples.parquet |
| sha256 | 272f90ee770f367fc347eaffdfb1a92f22f50b4a91ff913d7b08e2bcccce1781 |
