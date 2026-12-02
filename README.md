seg_v1 is working fine, area which we gave is 2500
seg_v2 is working better when we gave min area 2000 and we find out blackdot connections there
seg_v3 is working fine and in the lens part it is detecting inside the lens 
seg_v4 is working fine for lens images but without lens one it is not detecting proper segmentation and missing some grey smears


seg_v5 is working better for both with lens and without lens and the parameters we used are D:\lens\results_v5check

seg_v6 is also working fine as some of the not detected part in v5 is detecting now, the results are stored in results_v6

seg_v7 is working better compared to v6 and no tears are detected, and no numbers are detected
results are stored in results_v7

seg_v8 is now not detecting the actual defect and precision is good and detections are also good compared to previous versions
seg_v8_inpaint_backup.py is combination of inpaint and segmentedandthe results are
results_v8_inpaint

results_v8_impaint_image check will have results which excludes text along with mask area

seg_v8_inpaint.py is working fine and mask on text removal also working okay on that , we only need to mask clearly for some regions and some text and results are stored in result_v8_impaint_text_check

seg_v9 is good,and results are results_v9_checking_backup with faint solidity 0.40 and with faint solidity 0.80 the results are stored in results_v9_sol_80 , wrt to text and smoothness we tried here


SEG_V10 is for any resolution images,  and it is good with segmentation and those  and the results are results_v10_imagewise
seg_v10_v2 is working good and only issue is with 13 image , lens is misplacing and the results are results_v10_v2_check

seg_v10_v3.py is working good with every aspect, lens misplace came correct, no dark spears, 
seg_v10_v4.py is included this timings

seg_v11 with some function gpu and time has reduced from 16 sec to 10 sec


seg_v12 has reduced from 16 sec to 5 sec with helper function of gpu_inpaint
