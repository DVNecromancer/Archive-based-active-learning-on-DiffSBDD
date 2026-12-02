#!/usr/bin/env bash
# Unchanged-pretrained-DiffSBDD baseline arm, as published. Verbatim record - do not edit.
# Tool directory: baseline_10_rounds
# This is the resume invocation (from round 11, stage sampling); rounds 1-10
# used the same flags without --resume/--resume_round/--resume_from.
#
# Round seeds are 42 + 100000 * (round - 1): --seed_stride is not given here, so
# baseline_loop.py's default of 100000 applies.
#
# The paths below are the author's own. The receptor, Glide grid and
# reference pose they point at are in ../6CM4_case_study/ - see
# README.md in this directory for the mapping.

python -u /home/wei/Desktop/DiffSBDD/DiffSBDD_model/baseline_10_rounds/baseline_loop.py \
  --resume \
  --resume_round 11 \
  --resume_from sampling \
  --run_dir /home/wei/Desktop/DiffSBDD/archive_training/baseline_no_training_all_filters_stereo0_3_modern \
  --start_round_index 1 \
  --num_rounds 20 \
  --checkpoint /home/wei/Desktop/DiffSBDD/DiffSBDD_model/checkpoints/crossdocked_fullatom_cond.ckpt \
  --tools_dir /home/wei/Desktop/DiffSBDD/DiffSBDD_model/baseline_10_rounds \
  --repo_dir /home/wei/Desktop/DiffSBDD/DiffSBDD_model \
  --pdbfile /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_grid_4_inter.pdb \
  --ref_ligand /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_ref_pose.sdf \
  --grid_zip /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_grid_ASP114_hbond.zip \
  --reference_pose /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_ref_pose.sdf \
  --receptor_pdb /home/wei/Desktop/DiffSBDD/DRD2_inactive_test/receptor_n_pose/6CM4_grid_4_inter.pdb \
  --seed 42 \
  --seed_mode increment \
  --target_unique 20000 \
  --batch_n 50 \
  --sampling_batch_multiplier 2.0 \
  --allow_partial_sampling \
  --partial_min_unique 19000 \
  --parallel_sampling \
  --sampling_gpus 0,1 \
  --parallel_initial_oversample_factor 1.20 \
  --parallel_fill_oversample_factor 1.25 \
  --parallel_max_fill_rounds 5 \
  --parallel_fill_gpu 0 \
  --workers 40 \
  --num_cpu_threads 1 \
  --target_prefix 6CM4 \
  --max_poses 5 \
  --dock_timeout 3600 \
  --docking_progress_write_every 25 \
  --glide_precision SP \
  --glide_postdock_npose 100 \
  --no_shape_similarity \
  --required_mode explicit \
  --check_required_saltbridge \
  --required_resnum 114 \
  --required_resname ASP \
  --required_chain A \
  --required_target_atom_names OD1 OD2 \
  --required_pass_mode same_group \
  --required_contact_dist_max 4.0 \
  --required_hbond_h_acceptor_dist_max 2.5 \
  --required_hbond_donor_acceptor_dist_max 3.5 \
  --required_hbond_angle_min 120 \
  --required_compat_interaction_similarity none \
  --controlled_interaction "TRP:A:386|PiPi_ETF" \
  --controlled_interaction_mode all \
  --pose_metrics DS:1 \
  --variant_metrics DS:1 \
  --failed_variant_pose_policy docking_score \
  --allow_zero_selection \
  --hbd_min 0 \
  --hbd_max 2 \
  --require_boiled_egg_yolk \
  --require_chembl_ring_system \
  --formal_charge_min 0 \
  --formal_charge_max 1 \
  --cation_count_min 0 \
  --cation_count_max 1 \
  --rotatable_bonds_min 0 \
  --rotatable_bonds_max 6 \
  --consecutive_rotatable_bonds_min 0 \
  --consecutive_rotatable_bonds_max 5 \
  --heavy_atom_count_min 24 \
  --heavy_atom_count_max 34 \
  --stereocenter_count_min 0 \
  --stereocenter_count_max 3 \
  --require_no_structural_alerts \
  --docking_score_min -8.687 \
  --collect_passing \
  2>&1 | tee /home/wei/Desktop/DiffSBDD/archive_training/logs/baseline_no_training_round11_20_resume_sampling.log
