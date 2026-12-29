# For customized scp

course:
	scp agent:~/Lab_114062108/data/raw_course_snapshot.json data/

tool_preview:
	scp agent:~/Lab_114062108/results/tool_schemas.json results/
	scp agent:~/Lab_114062108/results/tool_instructions.md results/

q2_code:
	scp src/chats/chat_session.py agent:~/Lab_114062108/src/chats/
	scp run_q2_team.py agent:~/Lab_114062108/

q2_result:
	scp agent:~/Lab_114062108/results/q2_results.json results/Lab2/
	scp agent:~/Lab_114062108/results/q2_spec_a.json results/Lab2/
	scp agent:~/Lab_114062108/results/q2_spec_b.json results/Lab2/
	scp agent:~/Lab_114062108/results/q2_manager.json results/Lab2/

q4_result:
	scp agent:~/Lab_114062108/results/q4_results.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_mixed_spec_a.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_mixed_spec_b.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_mixed_manager.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_uniform_spec_a.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_uniform_spec_b.json results/Lab2/
	scp agent:~/Lab_114062108/results/q4_uniform_manager.json results/Lab2/

